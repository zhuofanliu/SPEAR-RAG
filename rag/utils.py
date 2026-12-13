import re


def clean_str(s):
    try:
        s = str(s)
    except Exception:
        s = ''
    s = s.strip()
    if len(s) > 1 and s[-1] == '.':
        s = s[:-1]
    s = re.sub(r"\s+", " ", s)
    return s.lower()
