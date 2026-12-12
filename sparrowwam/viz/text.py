"""PIL text with a Latin font for ASCII and a CJK fallback for everything else (no single local font has both)."""
from PIL import ImageFont

LATIN = '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'
CJK = '/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf'
_cache = {}


def _fonts(size):
    if size not in _cache:
        _cache[size] = (ImageFont.truetype(LATIN, size), ImageFont.truetype(CJK, size))
    return _cache[size]


def draw_text(draw, xy, text, size=16, fill=(20, 20, 20)):
    lat, cjk = _fonts(size)
    x, y = xy
    run, run_ascii = '', None
    for ch in text + '\0':
        is_ascii = ord(ch) < 128
        if ch == '\0' or (run and is_ascii != run_ascii):
            f = lat if run_ascii else cjk
            draw.text((x, y + (1 if run_ascii else 0)), run, font=f, fill=fill)
            x += draw.textlength(run, font=f)
            run = ''
        if ch != '\0':
            run += ch; run_ascii = is_ascii
    return x
