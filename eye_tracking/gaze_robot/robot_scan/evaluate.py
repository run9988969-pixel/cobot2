#!/usr/bin/env python3
"""Evaluation figures of gaze pointing and robot looking, from the logs of real use. Reads only, never moves anything.

    .venv/bin/python robot_scan/evaluate.py                       # today
    .venv/bin/python robot_scan/evaluate.py --day 20261228

Honest test set = looks confirmed AFTER the newest calibration was saved (it never saw them). Truth = the place the user
confirmed (sticker, object or a click on the picture). Writes results/eval_<day>_<person>.md and .json. Goals: GOALS below.
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import gaze_objects as go  # noqa: E402
import person  # noqa: E402

RESULTS = HERE.parent / "results"
# goal, better = lower / higher. The closest stickers about 140 mm: beyond half of that the neighbour is nearer
GOALS = {"table_median_mm": (30, "low"), "table_p90_mm": (75, "low"), "wall_median_mm": (50, "low"), "wall_p90_mm": (70, "low"),
         "first_guess": (0.9, "high"), "offered": (0.95, "high"), "trips_ok": (0.95, "high"), "stops_ok": (1.0, "high"),
         "wait_s": (10, "low"), "remeasure_mm": (15, "low")}


def day_time(text):
    return time.mktime(time.strptime(text, "%Y%m%d_%H%M%S"))


def wilson(k, n, z=1.96):
    """95 % range of a rate; wide when there are few tries."""
    if not n:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, m - h), min(1.0, m + h)


def spread(e):
    """95 % range of the median (bootstrap)."""
    e = np.asarray(e, float)
    m = np.median(np.random.default_rng(0).choice(e, (4000, len(e))), axis=1)
    return [round(float(v)) for v in np.percentile(m, [2.5, 97.5])]


def looks(day, who):
    out = []
    f = RESULTS / "gaze_confirmed.jsonl"
    for line in f.read_text().splitlines() if f.exists() else []:
        d = json.loads(line)
        if time.strftime("%Y%m%d", time.localtime(d["t"])) != day or not person.fits(d.get("user"), who) or d["gaze_point"] is None or d.get("cut"):
            continue
        o, p, g = (np.array(d[k], float) for k in ("eye", "point", "gaze_point"))
        d.update(mm=float(np.linalg.norm(p - g)), deg=float(go.angle(p - o, g - o)))
        out.append(d)
    return out


def known(session):
    import cv2
    m = HERE.parent / "scans" / session / "mosaic"
    w = json.loads((m / "mosaic.json").read_text())["wall"]
    return go.find_stickers(cv2.imread(str(m / "wall_raw.png")), (*w["y_mm"], *w["z_mm"]), w["x_mm"])


def guesses(ls):
    """Would the right sticker have been offered first / at all by today's program (gaze_confirm.places)? Wall only: the log does
    not hold the objects that lay on the table."""
    import gaze_confirm as gc
    st = {s: known(s) for s in {d["session"] for d in ls}}
    for d in ls:
        d["first"] = d["offered"] = None
        if d["surface"] != "wall":
            continue
        o, g, p = (np.array(d[k], float) for k in ("eye", "gaze_point", "point"))
        names = gc.places(o, (g - o) / np.linalg.norm(g - o), d["surface"], g, [], st[d["session"]], 1.0)[:-1]
        near = [np.linalg.norm(q["point"] - p) < 25 for q in names]
        d["first"], d["offered"] = bool(near and near[0]), any(near)
        if st[d["session"]]:
            d["from_map"] = min((float(np.linalg.norm(np.array(s["pos"]) - p)) for s in st[d["session"]]), default=None)


def robot(day):
    f = RESULTS / "robot_look_log.txt"
    ev = []
    for line in f.read_text().splitlines() if f.exists() else []:
        if line[:10].replace("-", "") == day and line[21:22] == "{":      # not the "asked:" lines
            ev.append((time.mktime(time.strptime(line[:19], "%Y-%m-%d %H:%M:%S")), eval(line[21:], {"__builtins__": {}})))      # our own log: a dict
    r = dict(trips=0, arrived=0, back=0, back_tries=0, by_hand=0, errors=[], wait=[])
    leg = None
    for t, d in ev:
        s = d["state"]
        if s == "planning":
            leg, t0 = "go", t
        elif s == "moving":
            if leg != "go":
                leg = "back"
                r["back_tries"] += 1
            else:
                r["trips"] += 1
                leg = "going"
        elif s == "arrived":
            r["arrived"] += 1
            r["wait"].append(t - t0)
            leg = None
        elif s == "back":
            r["back"] += 1
            leg = None
        elif s == "failed":
            if d.get("stopped") and "by hand" in d["why"]:
                r["by_hand"] += 1
            elif "STOP COMMAND" in d["why"] or not ("by hand" in d["why"] or "ended" in d["why"]):
                r["errors"].append(d["why"])
            elif leg == "going":
                r["cancelled_at_arrival"] = r.get("cancelled_at_arrival", 0) + 1
            leg = None
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--day", default=time.strftime("%Y%m%d"))
    ap.add_argument("--user", default=person.key(), help="who looked (person.py); default: chosen in the calibration window")
    args = ap.parse_args()
    day, who = args.day, args.user
    ls = looks(day, who)
    cals = [f for f in sorted((RESULTS / "gaze_table_test").glob(f"{day}_*.json"))
            if (d := json.loads(f.read_text())) and (d.get("result") or {}).get("model") and person.fits(d.get("user"), who)]
    since = day_time(cals[-1].stem) if cals else 0
    test = [d for d in ls if d["t"] > since]
    guesses(test)
    M = {}

    def add(key, name, value, n, rng, unit):
        goal, way = GOALS.get(key, (None, None))
        ok = None if goal is None or value is None else (value <= goal if way == "low" else value >= goal)
        M[key] = dict(name=name, value=value, n=n, range95=rng, unit=unit, goal=goal, ok=ok)
    for s, word in (("table", "테이블"), ("wall", "벽")):
        e = [d["mm"] for d in test if d["surface"] == s]
        if e:
            add(f"{s}_median_mm", f"{word} 시선 오차, 보통(중앙값)", float(np.median(e)), len(e), spread(e), "mm")
            add(f"{s}_p90_mm", f"{word} 시선 오차, 큰 경우(90%)", float(np.percentile(e, 90)), len(e), None, "mm")
            add(f"{s}_deg", f"{word} 시선 각도 오차, 보통", float(np.median([d["deg"] for d in test if d["surface"] == s])), len(e), None, "deg")
    asked = [d for d in test if d["first"] is not None]
    if asked:
        for key, name in (("first", "벽에서 첫 후보가 맞은 비율"), ("offered", "벽 후보 목록에 정답이 있던 비율")):
            k = sum(d[key] for d in asked)
            add("first_guess" if key == "first" else key, name, k / len(asked), len(asked), wilson(k, len(asked)), "rate")
    r = robot(day)
    n = r["trips"] - r["by_hand"] - r.get("cancelled_at_arrival", 0)      # rough: stops on the way back count for the way back
    ways, fine = r["trips"] + r["back_tries"], r["arrived"] + r["back"]
    meant = ways - r["by_hand"] - r.get("cancelled_at_arrival", 0)
    if ways:
        add("trips_ok", "로봇 이동 성공 (사람이 멈춘 것 제외)", fine / meant if meant else None, meant, wilson(fine, meant), "rate")
        add("stops_ok", "이동 중 정지가 들은 비율", None if not r["by_hand"] else 1 - sum("STOP COMMAND" in e for e in r["errors"]) / r["by_hand"], r["by_hand"],
            wilson(r["by_hand"], r["by_hand"]), "rate")
    if r["wait"]:
        add("wait_s", "스페이스 -> 로봇 사진까지, 보통", float(np.median(r["wait"])), len(r["wait"]), [min(r["wait"]), max(r["wait"])], "s")
    m = [d["from_map"] for d in test if d["measured"] and d.get("from_map") is not None]
    if m:
        add("remeasure_mm", "로봇 카메라로 다시 잰 위치와 지도 차이, 보통", float(np.median(m)), len(m), [round(min(m)), round(max(m))], "mm")

    def show(x):
        v = x["value"]
        return "-" if v is None else f"{v / 10:.1f}cm" if x["unit"] == "mm" else f"{v:.0%}" if x["unit"] == "rate" else f"{v:.1f}{'°' if x['unit'] == 'deg' else '초'}"

    def goal(x):
        if x["goal"] is None:
            return "-"
        y = dict(x, value=x["goal"])
        return show(y) + (" 이하" if x["unit"] in ("mm", "s") else " 이상")

    def rng(x):
        if x["range95"] is None:
            return "-"
        a, b = (show(dict(x, value=v)) for v in x["range95"])
        return f"{a} ~ {b}"
    lines = [f"# 시선·로봇 보기 평가 {day}", "",
             f"시험 자료: 마지막 보정({cals[-1].stem if cals else '없음'}) 뒤에 사용자가 확정한 {len(test)}번 (하루 전체 {len(ls)}번). 보정에 쓰지 않은 자료다.",
             "정답은 사용자가 확정한 자리다. 목표값은 제안이며 팀에서 정한 값이 아니다.", "",
             "| 지표 | 결과 | 목표 | 판정 | 횟수 | 범위 |", "|---|---|---|---|---|---|"]
    lines += [f"| {x['name']} | {show(x)} | {goal(x)} | {'-' if x['ok'] is None else '달성' if x['ok'] else '미달'} | {x['n']} | {rng(x)} |" for x in M.values()]
    lines += ["", "범위: 오차 중앙값과 비율은 95% 신뢰구간, 시간과 지도 차이는 최소 ~ 최대.", "", "## 시험 한 번 한 번", "",
              "| 시각 | 면 | 정답 | 오차 | 첫 후보 |", "|---|---|---|---|---|"]
    lines += [f"| {time.strftime('%H:%M:%S', time.localtime(d['t']))} | {'벽' if d['surface'] == 'wall' else '테이블'} | {d['name']} | {d['mm'] / 10:.1f}cm | {'-' if d['first'] is None else '맞음' if d['first'] else '틀림'} |" for d in test]
    (RESULTS / f"eval_{day}_{who}.md").write_text("\n".join(lines) + "\n")
    (RESULTS / f"eval_{day}_{who}.json").write_text(json.dumps(dict(day=day, user=who, calibration=cals[-1].stem if cals else None, metrics=M, robot=r), ensure_ascii=False, indent=1, default=float))
    print("\n".join(lines))
    print("robot:", r)


if __name__ == "__main__":
    main()
