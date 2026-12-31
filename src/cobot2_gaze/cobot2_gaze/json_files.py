"""JSON 파일을 읽고 쓰는 유일한 곳. 시선 자료 폴더의 기록에만 쓴다. 노드끼리는 JSON이 아니라 `cobot2_msgs`로 주고받는다."""

from __future__ import annotations

import json
from pathlib import Path


def load_json(path):
    """반드시 있어야 하는 파일"""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def read_json(path):
    """파일이 없거나 깨졌으면 None"""
    try:
        return load_json(path)
    except (OSError, ValueError):
        return None


def save_json(path, d, indent=None):
    """쓰는 도중에 꺼져도 예전 파일이 남는다. numpy 숫자는 소수로 적는다."""
    path = Path(path)
    part = path.with_suffix(".tmp")
    part.write_text(json.dumps(d, ensure_ascii=False, indent=indent, default=float) + "\n", encoding="utf-8")
    part.replace(path)


def read_lines(path):
    """한 줄에 하나씩 적은 기록. 파일이 없으면 빈 목록"""
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()] if path.exists() else []


def add_line(path, d):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(d, ensure_ascii=False) + "\n")
