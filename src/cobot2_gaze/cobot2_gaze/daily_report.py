"""하루 동안 실제로 쓴 기록에서 시선과 로봇 보기의 성적을 정리한다. 읽기만 하고 아무것도 움직이지 않는다.

    python3 -m cobot2_gaze.daily_report --data-dir <시선 자료 폴더> [--day 20261230] [--user P01]
시험 자료는 마지막 시선 보정 뒤에 사용자가 확정한 것만 쓴다. 정답은 사용자가 확정한 자리다. 확정한 것이 보정에 더해지기 전의 오차를 잰다.
results/eval_<날짜>_<사람>.md와 .json을 쓴다. 예전 프로그램의 gaze_confirmed.jsonl도 읽는다.
"""

from __future__ import annotations

import argparse
import json
import math
import time

import cv2
import numpy as np

from .data_store import DataStore, fits, read_json
from .dots import find_stickers
from .gaze_geometry import angle

# 목표 (제안이며 팀에서 정한 값이 아니다), 좋은 쪽
GOALS = dict(table_median_mm=(30, "low"), table_p90_mm=(75, "low"), wall_median_mm=(50, "low"), wall_p90_mm=(70, "low"), first_guess=(0.9, "high"),
             offered=(0.95, "high"), trips_ok=(0.95, "high"), stops_ok=(1.0, "high"), wait_s=(10, "low"), remeasure_mm=(15, "low"))
SURFACES = dict(table="테이블", wall="벽", drawer="앞 서랍")


def wilson(k, n, z=1.96):
    """비율의 95% 범위. 횟수가 적으면 넓다."""
    if not n:
        return 0.0, 1.0
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, m - h), min(1.0, m + h)


def spread(e):
    """중앙값의 95% 범위 (다시 뽑기)"""
    m = np.median(np.random.default_rng(0).choice(np.asarray(e, float), (4000, len(e))), axis=1)
    return [float(v) for v in np.percentile(m, [2.5, 97.5])]


def lines_of(f):
    return [json.loads(x) for x in f.read_text().splitlines() if x.strip()] if f.exists() else []


def on(day, t):
    return time.strftime("%Y%m%d", time.localtime(t)) == day


def looks(store, day, user):
    out = []
    for d in lines_of(store.results / "gaze_confirmed.jsonl"):
        if not on(day, d["t"]) or not fits(d.get("user"), user) or d.get("cut"):
            continue
        eye, point = np.array(d["eye"], float), np.array(d["point"], float)
        if d.get("off_deg") is not None:
            deg = d["off_deg"]
            mm = 2 * np.linalg.norm(point - eye) * math.sin(math.radians(deg / 2))
        elif d.get("gaze_point"):                       # 예전 프로그램의 기록
            g = np.array(d["gaze_point"], float)
            deg, mm = angle(point - eye, g - eye), np.linalg.norm(point - g)
        else:
            continue
        out.append(dict(d, deg=float(deg), mm=float(mm)))
    return out


def from_map(store, tests):
    """벽 스티커를 확정했을 때, 로봇 카메라로 다시 잰 자리와 스캔 사진 속 자리의 차이"""
    known, out = {}, []
    for d in tests:
        if d["surface"] != "wall" or not d.get("measured"):
            continue
        if d["session"] not in known:
            m = store.root / "scans" / d["session"] / "mosaic"
            w = (read_json(m / "mosaic.json") or {}).get("wall")
            known[d["session"]] = find_stickers(cv2.imread(str(m / "wall_raw.png")), (*w["y_mm"], *w["z_mm"]), w["x_mm"]) if w else []
        gaps = [float(np.linalg.norm(np.subtract(s["pos"], d["point"]))) for s in known[d["session"]]]
        out += [min(gaps)] if gaps and min(gaps) < 60 else []
    return out


def measure(store, day, user):
    """(성적표, 시험 자료, 하루 전체 횟수, 마지막 보정 이름)"""
    cals = [f for f in sorted(store.calibrations.glob(f"{day}_*.json"))
            if (d := read_json(f)) and (d.get("result") or {}).get("model") and fits(d.get("user"), user)]
    since = time.mktime(time.strptime(cals[-1].stem, "%Y%m%d_%H%M%S")) if cals else 0
    every = looks(store, day, user)
    test, table = [d for d in every if d["t"] > since], {}

    def add(key, name, value, n, between, unit):
        goal, way = GOALS.get(key, (None, None))
        good = None if goal is None or value is None else value <= goal if way == "low" else value >= goal
        table[key] = dict(name=name, value=value, n=n, range95=between, unit=unit, goal=goal, ok=good)
    for s, word in SURFACES.items():
        e = [d["mm"] for d in test if d["surface"] == s]
        if e:
            add(f"{s}_median_mm", f"{word} 시선 오차, 보통(중앙값)", float(np.median(e)), len(e), spread(e), "mm")
            add(f"{s}_p90_mm", f"{word} 시선 오차, 큰 경우(90%)", float(np.percentile(e, 90)), len(e), None, "mm")
            add(f"{s}_deg", f"{word} 시선 각도 오차, 보통", float(np.median([d["deg"] for d in test if d["surface"] == s])), len(e), None, "deg")
    for key, field, name in (("first_guess", "first", "첫 후보가 맞은 비율"), ("offered", "offered", "후보 목록에 정답이 있던 비율")):
        asked = [bool(d[field]) for d in test if d.get(field) is not None]
        if asked:
            add(key, name, sum(asked) / len(asked), len(asked), wilson(sum(asked), len(asked)), "rate")
    trips = [d for d in lines_of(store.results / "robot_looks.jsonl") if on(day, d["t"]) and d["moved"]]
    meant, stopped = [d for d in trips if not d["by_hand"]], [d for d in trips if d["by_hand"] and d["state"] == "failed"]
    if meant:
        fine = sum(d["state"] != "failed" for d in meant)
        add("trips_ok", "로봇 이동 성공 (사람이 멈춘 것 제외)", fine / len(meant), len(meant), wilson(fine, len(meant)), "rate")
    if stopped:
        heard = sum("확인하지 못" not in d["why"] for d in stopped)
        add("stops_ok", "이동 중 정지가 들은 비율", heard / len(stopped), len(stopped), wilson(heard, len(stopped)), "rate")
    wait = [d["seconds"] for d in trips if d["cmd"] == "look" and d["state"] == "arrived"]
    if wait:
        add("wait_s", "스페이스 → 로봇 사진까지, 보통", float(np.median(wait)), len(wait), [min(wait), max(wait)], "s")
    gaps = from_map(store, test)
    if gaps:
        add("remeasure_mm", "로봇 카메라로 다시 잰 위치와 지도 차이, 보통", float(np.median(gaps)), len(gaps), [min(gaps), max(gaps)], "mm")
    return table, test, len(every), cals[-1].stem if cals else None


def write(day, table, test, total, calibration) -> str:
    def show(v, unit):
        return "-" if v is None else f"{v / 10:.1f}cm" if unit == "mm" else f"{v:.0%}" if unit == "rate" else f"{v:.1f}{'°' if unit == 'deg' else '초'}"
    out = [f"# 시선·로봇 보기 평가 {day}", "", f"시험 자료: 마지막 보정({calibration or '없음'}) 뒤에 사용자가 확정한 {len(test)}번 (하루 전체 {total}번).",
           "정답은 사용자가 확정한 자리다. 목표값은 제안이며 팀에서 정한 값이 아니다.", "", "| 지표 | 결과 | 목표 | 판정 | 횟수 | 범위 |", "|---|---|---|---|---|---|"]
    for x in table.values():
        goal = "-" if x["goal"] is None else show(x["goal"], x["unit"]) + (" 이하" if x["unit"] in ("mm", "s") else " 이상")
        between = "-" if x["range95"] is None else " ~ ".join(show(v, x["unit"]) for v in x["range95"])
        out.append(f"| {x['name']} | {show(x['value'], x['unit'])} | {goal} | {'-' if x['ok'] is None else '달성' if x['ok'] else '미달'} | {x['n']} | {between} |")
    out += ["", "범위: 오차 중앙값과 비율은 95% 신뢰구간, 시간과 지도 차이는 최소 ~ 최대.", "", "## 시험 한 번 한 번", "",
            "| 시각 | 면 | 정답 | 오차 | 첫 후보 |", "|---|---|---|---|---|"]
    for d in test:
        first = "-" if d.get("first") is None else "맞음" if d["first"] else "틀림"
        out.append(f"| {time.strftime('%H:%M:%S', time.localtime(d['t']))} | {SURFACES.get(d['surface'], d['surface'])} | {d['name']} | {d['mm'] / 10:.1f}cm | {first} |")
    return "\n".join(out) + "\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="")
    ap.add_argument("--day", default=time.strftime("%Y%m%d"))
    ap.add_argument("--user", default="")
    args = ap.parse_args()
    try:
        store = DataStore(args.data_dir)
    except FileNotFoundError as e:
        raise SystemExit(str(e)) from e
    user = args.user or store.user()
    table, test, total, calibration = measure(store, args.day, user)
    text = write(args.day, table, test, total, calibration)
    store.results.mkdir(exist_ok=True)
    f = store.results / f"eval_{args.day}_{user}.md"
    f.write_text(text)
    f.with_suffix(".json").write_text(json.dumps(dict(day=args.day, user=user, calibration=calibration, metrics=table), ensure_ascii=False, indent=1, default=float))
    print(text + f"\n저장: {f}")


if __name__ == "__main__":
    main()
