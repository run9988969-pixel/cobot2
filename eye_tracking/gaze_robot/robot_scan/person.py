"""Who looks: a code (P01, P02 ...), never a name, and with or without glasses. The gaze calibration belongs to that pair, the maps
and the webcam position do not. The calibration window (calib_ui.py) writes the choice, all gaze programs read it."""
import json
import re
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "results" / "gaze_person.json"
GLASSES = {None: "", True: "+glasses", False: "-glasses"}


def read():
    """dict(code, glasses = True / False / None (not said), codes = all codes so far)"""
    try:
        d = json.loads(FILE.read_text())
    except (OSError, ValueError):
        d = {}
    code = d.get("code", "P01")
    return dict(code=code, glasses=d.get("glasses"), codes=sorted({"P01", code, *d.get("codes", [])}))


def write(code, glasses):
    if not re.fullmatch(r"P\d\d", code):
        raise ValueError("a code like P03, no name")
    d = dict(code=code, glasses=glasses, codes=sorted({*read()["codes"], code}))
    FILE.parent.mkdir(exist_ok=True)
    tmp = FILE.with_suffix(".tmp")
    tmp.write_text(json.dumps(d) + "\n")
    tmp.replace(FILE)


def key(d=None):
    d = d or read()
    return d["code"] + GLASSES[d["glasses"]]


def fits(owner, who):
    """May what was saved for owner be used by who? Saved without a word about glasses: used for both. No owner: files of 2026-12-28 = P01."""
    owner = owner or "P01"
    return owner == who or owner == who[:3]


def words(who):
    return who[:3] + {"+glasses": ", 안경 씀", "-glasses": ", 안경 안 씀"}.get(who[3:], "")
