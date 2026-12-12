"""Coverage-expanding flywheel: one-night orchestrator (one GPU job; training on the GPU, simulation on the node's CPUs).

Methods (all: seed data + per-round self-collected rollouts of the seed-0 model, S=16 per train scene, <= 8 successes
per scene, from-scratch 8000-step retraining each round, as in the earlier flywheel):
  plain   successes only (round 1 = the existing runs/gnr/fly/r1_cap8*, round-2 data = runs/gnr/fly/r2_train.npz)
  wt      + failures (<= 8 per scene) with loss weight beta * clip(max_lift / 10 cm, 0, 1)
  adp     + failures that supervise only tau < tau0 (high-noise end of the flow); tau0 chosen on val in round 1
  adprep  adp, and the flywheel collects with SVGD-style repulsive sampling (strength chosen on val with v0)
Step 0 reproduces v0 test pass@1/@64 (S=64); a miss by > 3 points halts everything (runs/gnr/night/HALT).

Idempotent: every task has a marker file; a requeued job skips finished tasks, trainings resume from last.pt.
  python scripts/gnr/night.py            (inside the sbatch job)
"""
import json
import os
import subprocess
import sys
import time

E = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.chdir(E)
PY = [sys.executable, '-W', 'ignore']
O = 'runs/gnr/night'
EV, LG = f'{O}/eval', f'{O}/logs'
FLY = 'runs/gnr/fly'
SEEDD, R1, R2P = f'{FLY}/seed_states.npz', f'{FLY}/r1_train.npz', f'{FLY}/r2_train.npz'
V0 = 'runs/gnr/v0/ema_5000.pt'
METHODS = ['plain', 'wt', 'adp', 'adprep']
SEEDS, ROUNDS = [0, 1, 2], [1, 2, 3]
TAUS, GAMMAS = [0.3, 0.6], [0.1, 0.3, 1.0]
MAX_GPU = int(os.environ.get('NIGHT_MAX_GPU', 4))
WORKERS = int(os.environ.get('NIGHT_WORKERS', 16))
REF_P1, REF_P64 = 0.4186, 0.72                    # maxwell v0 test S=64 (runs/gnr/fly/v0_test64.json)
for d in (O, EV, LG):
    os.makedirs(d, exist_ok=True)


def jload(p):
    return json.load(open(p))


def choice(name):
    p = f'{O}/choice_{name}.json'
    return jload(p)['value'] if os.path.exists(p) else None


def ckpt(m, r, s):
    if m == 'plain' and r == 1:
        return f'{FLY}/r1_cap8{"" if s == 0 else f"_s{s}"}/ema_8000.pt'
    if m == 'adp' and r == 1 and s == 0:
        return f'{O}/adp_t{choice("tau0")}_r1_s0/ema_8000.pt'
    return f'{O}/{m}_r{r}_s{s}/ema_8000.pt'


def data_file(m, r):
    if r == 1:
        return f'{O}/adprep_d1.npz' if m == 'adprep' else R1
    if m == 'plain' and r == 2:
        return R2P
    return f'{O}/{m}_d{r}.npz'


def train_args(m, tau0=None):
    a = ['--per_scene_cap', '8']
    if m == 'wt':
        a += ['--fail_cap', '8', '--fail_mode', 'lift', '--beta', '0.5']
    elif m in ('adp', 'adprep'):
        a += ['--fail_cap', '8', '--fail_mode', 'adp', '--tau0', str(tau0 if tau0 is not None else choice('tau0'))]
    return a


class Task:
    def __init__(self, name, kind, marker, cmd, deps=(), prio=(9,), after=None):
        self.name, self.kind, self.marker, self.cmd, self.deps, self.prio = name, kind, marker, cmd, deps, prio
        self.after = after                                  # callback when finished (selections, repro check)
        self.proc = None

    def done(self):
        return os.path.exists(self.marker)


T = {}


def add(t):
    T[t.name] = t


def train_task(name, out, data_files, extra, deps, prio, seed):
    cmd = lambda: PY + ['scripts/gnr/train_gnr.py', '--out', out, '--data', ','.join(data_files()), '--steps', '8000',
                        '--save_at', '8000', '--seed', str(seed)] + extra()
    add(Task(name, 'gpu', f'{out}/ema_8000.pt', cmd, deps, prio))


def collect_task(name, out, ck, splits, S, seed, deps, prio, rep=lambda: 0.0, after=None):
    cmd = lambda: PY + ['scripts/gnr/collect.py', '--ckpt', ck(), '--splits', splits, '--S', str(S), '--seed', str(seed),
                        '--rep', str(rep()), '--workers', str(WORKERS), '--out', out]
    add(Task(name, 'sim', out.replace('.npz', '.json'), cmd, deps, prio, after))


# ---- step 0: reproduction
def repro_check():
    d = jload(f'{EV}/v0_test.json')['test_pass']
    ok = abs(d['1'] - REF_P1) <= 0.03 and abs(d['64'] - REF_P64) <= 0.03
    json.dump(dict(ok=ok, pass1=d['1'], pass64=d['64'], ref1=REF_P1, ref64=REF_P64), open(f'{O}/repro.json', 'w'))
    if not ok:
        open(f'{O}/HALT', 'w').write('reproduction failed\n')


collect_task('repro', f'{EV}/v0_test.npz', lambda: V0, 'test', 64, 0, (), (0,), after=repro_check)

# ---- repulsion strength on val with v0 (S=16; gamma 0 = iid reference with the same S)
for g in [0.0] + GAMMAS:
    collect_task(f'gam{g}', f'{EV}/v0_val16_rep{g}.npz', lambda: V0, 'val', 16, 0, ('repro',), (1,),
                 rep=lambda g=g: g)


def pick_gamma():
    res = {g: jload(f'{EV}/v0_val16_rep{g}.json')['val_pass'] for g in GAMMAS}
    best = max(GAMMAS, key=lambda g: (res[g]['16'], res[g]['1']))
    json.dump(dict(value=best, val=res), open(f'{O}/choice_gamma.json', 'w'), indent=1)


add(Task('pick_gamma', 'cpu', f'{O}/choice_gamma.json', None, tuple(f'gam{g}' for g in GAMMAS), (1,),
         after=pick_gamma))

# ---- tau0 on val: adp round 1 seed 0
for tau in TAUS:
    out = f'{O}/adp_t{tau}_r1_s0'
    train_task(f'tr_adp_t{tau}', out, lambda: [SEEDD, R1], lambda tau=tau: train_args('adp', tau), (), (0, 0), 0)
    collect_task(f'ev_adp_t{tau}', f'{EV}/adp_t{tau}_r1_s0_val.npz', lambda out=out: f'{out}/ema_8000.pt', 'val', 64,
                 0, (f'tr_adp_t{tau}', 'repro'), (2, 0))


def pick_tau():
    res = {t: jload(f'{EV}/adp_t{t}_r1_s0_val.json')['val_pass'] for t in TAUS}
    best = max(TAUS, key=lambda t: (res[t]['64'], res[t]['1']))
    json.dump(dict(value=best, val=res), open(f'{O}/choice_tau0.json', 'w'), indent=1)


add(Task('pick_tau', 'cpu', f'{O}/choice_tau0.json', None, tuple(f'ev_adp_t{t}' for t in TAUS), (2,), after=pick_tau))

# ---- adprep round-1 data: v0 with repulsion
collect_task('col_adprep_d1', f'{O}/adprep_d1.npz', lambda: V0, 'train,train_aug', 16, 101, ('pick_gamma',), (2, 1),
             rep=lambda: choice('gamma'))

# ---- the flywheel chains
for mi, m in enumerate(METHODS):
    for r in ROUNDS:
        # data for round r (r >= 2 collected from the round r-1 seed-0 model)
        if r >= 2 and not (m == 'plain' and r == 2):
            collect_task(f'col_{m}_d{r}', data_file(m, r), lambda m=m, r=r: ckpt(m, r - 1, 0), 'train,train_aug', 16,
                         100 * r + mi, (f'tr_{m}_r{r - 1}_s0', 'pick_tau', 'pick_gamma'), (2, r),
                         rep=(lambda: choice('gamma')) if m == 'adprep' else (lambda: 0.0))
        for s in SEEDS:
            name = f'tr_{m}_r{r}_s{s}'
            dfs = lambda m=m, r=r: [SEEDD] + [data_file(m, k) for k in range(1, r + 1)]
            deps = tuple(f'col_{m}_d{k}' for k in range(2, r + 1) if f'col_{m}_d{k}' in T)
            if m in ('adp', 'adprep'):
                deps += ('pick_tau',)
            if m == 'adprep' and r == 1:
                deps += ('col_adprep_d1',)
            if m == 'plain' and r == 1:
                add(Task(name, 'gpu', ckpt(m, r, s), None, (), (0,)))          # existing model
            elif m == 'adp' and r == 1 and s == 0:
                add(Task(name, 'cpu', f'{O}/choice_tau0.json', None, ('pick_tau',), (0,)))   # = tuned run
            else:
                train_task(name, f'{O}/{m}_r{r}_s{s}', dfs, lambda m=m: train_args(m), deps, (1, r, s), s)
            ev_deps = (name, 'repro', 'pick_tau', 'pick_gamma')
            collect_task(f'ev_{m}_r{r}_s{s}', f'{EV}/{m}_r{r}_s{s}_val.npz', lambda m=m, r=r, s=s: ckpt(m, r, s),
                         'val', 64, 0, ev_deps, (3, r, s))
            if m == 'adprep':
                collect_task(f'evrep_{m}_r{r}_s{s}', f'{EV}/{m}_r{r}_s{s}_valrep.npz',
                             lambda m=m, r=r, s=s: ckpt(m, r, s), 'val', 64, 0, ev_deps, (3, r, s, 1),
                             rep=lambda: choice('gamma'))
            for rr in (1, 3):                                                   # test: round 1 and round 3
                if r == rr:
                    collect_task(f'te_{m}_r{r}_s{s}', f'{EV}/{m}_r{r}_s{s}_test.npz',
                                 lambda m=m, r=r, s=s: ckpt(m, r, s), 'test', 64, 0, ev_deps, (4, -r, s))
                    if m == 'adprep':
                        collect_task(f'terep_{m}_r{r}_s{s}', f'{EV}/{m}_r{r}_s{s}_testrep.npz',
                                     lambda m=m, r=r, s=s: ckpt(m, r, s), 'test', 64, 0, ev_deps, (4, -r, s, 1),
                                     rep=lambda: choice('gamma'))
collect_task('te_v0rep', f'{EV}/v0_testrep.npz', lambda: V0, 'test', 64, 0, ('pick_gamma',), (4, 0),
             rep=lambda: choice('gamma'))


# NIGHT_SHARD=i/n: this process runs only every n-th pending simulation task (by priority), so several CPU jobs
# can share the remaining evaluations without overlap (all trainings and selections must already be done). The split
# is over all simulation tasks, done or not, so it does not depend on when each job starts.
SHARD = os.environ.get('NIGHT_SHARD')
if SHARD:
    si, sn = map(int, SHARD.split('/'))
    sims = sorted([t for t in T.values() if t.kind == 'sim'], key=lambda t: (t.prio, t.name))   # fixed split
    for i, t in enumerate(sims):
        if i % sn != si:
            del T[t.name]
    O_STATUS = f'{O}/status_shard{si}.json'
else:
    O_STATUS = f'{O}/status.json'


def status(msg=''):
    st = {n: ('done' if t.done() else 'run' if t.proc else 'wait') for n, t in T.items()}
    json.dump(dict(time=time.strftime('%F %T'), msg=msg, tasks=st), open(O_STATUS, 'w'), indent=0)


def main():
    env = dict(os.environ, OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
    running = []
    while True:
        halted = os.path.exists(f'{O}/HALT')
        for t in list(running):
            rc = t.proc.poll()
            if rc is None:
                continue
            running.remove(t)
            t.proc = None
            print(time.strftime('%T'), 'finished', t.name, rc, flush=True)
            if rc == 0 and t.after:
                t.after()
            if rc != 0:
                t.failed = getattr(t, 'failed', 0) + 1
        for t in T.values():                                # pure-python selection steps
            if t.kind == 'cpu' and all(d in T for d in t.deps) and not t.done() and t.after and all(T[d].done() for d in t.deps):
                t.after()
        pend = [t for t in T.values() if not t.done() and t.proc is None and getattr(t, 'failed', 0) < 2
                and t.cmd is not None and all(d not in T or T[d].done() for d in t.deps)]
        if os.path.exists(f'{O}/STOP_GPU_JOB') and os.environ.get('NIGHT_ROLE') == 'gpu':
            halted = True                                   # hand the remaining simulation to the CPU job
        if not halted:
            for kind, cap in (('sim', 1), ('gpu', MAX_GPU)):
                free = cap - sum(t.kind == kind for t in running)
                for t in sorted([t for t in pend if t.kind == kind], key=lambda t: t.prio)[:max(free, 0)]:
                    log = open(f'{LG}/{t.name}.log', 'a')
                    th = os.environ.get('NIGHT_SIM_THREADS', '1') if t.kind == 'sim' else '1'
                    t.proc = subprocess.Popen(t.cmd(), stdout=log, stderr=subprocess.STDOUT,
                                              env=dict(env, OMP_NUM_THREADS=th, MKL_NUM_THREADS=th))
                    running.append(t)
                    print(time.strftime('%T'), 'start', t.name, flush=True)
        left = [t for t in T.values() if not t.done() and getattr(t, 'failed', 0) < 2]
        status('halted' if halted else '')
        if not running and (halted or not left or not any(t.cmd and all(d not in T or T[d].done() for d in t.deps)
                                                          and getattr(t, 'failed', 0) < 2 for t in left)):
            print('exit; not done:', [t.name for t in left], flush=True)
            if SHARD:
                return
            open(f'{O}/NIGHT_DONE', 'w').write(json.dumps([t.name for t in left]))
            return
        time.sleep(20)


if __name__ == '__main__':
    main()
