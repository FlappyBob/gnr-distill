"""finetune_verified.py without the closing evaluation."""
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
sys.argv.append('--no_eval')
import finetune_verified  # noqa: E402

if __name__ == '__main__':
    finetune_verified.main()
