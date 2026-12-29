#!/usr/bin/env bash
# gaze_robot 이 쓰는 .venv-map/bin/python 대신. 새로 설치하지 않고 이미 있는 파이썬 두 개로 나눠 맡긴다.
#   SAM 2          → .venv 의 파이썬 (torch, ultralytics)
#   테이블과 지도  → 시스템 파이썬 (ROS, open3d)
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
case "${1:-}" in
    */gaze_sam.py) exec "$ROOT/.venv/bin/python" "$@" ;;
    *) exec /usr/bin/python3 "$@" ;;
esac
