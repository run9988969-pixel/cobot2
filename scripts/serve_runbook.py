#!/usr/bin/env python3
"""GPU 노트북과 개인 PC에서 동시에 런북(HTML)을 열람·체크 동기화하기 위한 표준 라이브러리 웹서버.

외부 패키지 의존성 없이 Python 내장 `http.server`만 사용하며:
  - `docs/` 정적 문서 서빙 (`/` 접속 시 `/track_a_demo_runbook.html` 자동 이동)
  - `/api/state` (`GET` / `POST`): 체크리스트 진행 상태 및 현장 실측 메모(IP, floor_z, 구역 좌표)를
    워크스페이스 미추적 경로(`runs/runbook_shared_state.json`)에 저장해 접속 중인 모든 브라우저 간 동기화.

실행 예:
  python3 scripts/serve_runbook.py --port 8080
"""

from __future__ import annotations

import argparse
from http import HTTPStatus
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
from typing import Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
DOCS_DIR = REPO_ROOT / "docs"
STATE_PATH = REPO_ROOT / "runs" / "runbook_shared_state.json"
_STATE_LOCK = threading.Lock()


def _load_state() -> Dict[str, object]:
    with _STATE_LOCK:
        if not STATE_PATH.is_file():
            return {"checks": [], "notes": ""}
        try:
            data = json.loads(STATE_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
        except Exception:
            pass
        return {"checks": [], "notes": ""}


def _save_state(payload: Dict[str, object]) -> Dict[str, object]:
    clean = {
        "checks": [bool(v) for v in payload.get("checks", [])] if isinstance(payload.get("checks"), list) else [],
        "notes": str(payload.get("notes", ""))[:8000],
        "updated_ms": payload.get("updated_ms", 0),
    }
    with _STATE_LOCK:
        STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
        STATE_PATH.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    return clean


def _detect_host_ips() -> List[str]:
    ips: List[str] = []
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, family=socket.AF_INET):
            ip = info[4][0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except Exception:
        pass
    for probe_target in (("192.168.1.1", 80), ("8.8.8.8", 80)):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect(probe_target)
            ip = s.getsockname()[0]
            if ip and not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
        except Exception:
            pass
        finally:
            s.close()
    return ips


class RunbookRequestHandler(SimpleHTTPRequestHandler):
    """`docs/` 정적 서빙 + `/api/state` 공유 상태 엔드포인트 핸들러."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, directory=str(DOCS_DIR), **kwargs)

    def do_GET(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path in ("", "/"):
            self.send_response(HTTPStatus.FOUND)
            self.send_header("Location", "/track_a_demo_runbook.html")
            self.end_headers()
            return
        if path == "/api/state":
            body = json.dumps(_load_state(), ensure_ascii=False).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def do_POST(self) -> None:  # noqa: N802
        path = self.path.split("?", 1)[0]
        if path != "/api/state":
            self.send_error(HTTPStatus.NOT_FOUND, "Unknown endpoint")
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length < 0 or length > 65536:
                self.send_error(HTTPStatus.BAD_REQUEST, "Payload out of range")
                return
            raw = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw) if raw else {}
            if not isinstance(payload, dict):
                raise ValueError("JSON object expected")
            saved = _save_state(payload)
        except Exception as exc:
            self.send_error(HTTPStatus.BAD_REQUEST, f"Invalid JSON: {exc}")
            return
        body = json.dumps(saved, ensure_ascii=False).encode("utf-8")
        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve cobot2 HTML runbooks over LAN/Wi-Fi with shared checklist sync.")
    parser.add_argument("--host", default="0.0.0.0", help="Bind address (default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), RunbookRequestHandler)
    ips = _detect_host_ips()
    print("=" * 68)
    print(f"[cobot2 Runbook Server] Serving: {DOCS_DIR}")
    print(f"  Local : http://127.0.0.1:{args.port}/track_a_demo_runbook.html")
    for ip in ips:
        print(f"  LAN   : http://{ip}:{args.port}/")
    print(f"  Sync  : {STATE_PATH} (shared checklist & field notes across browsers)")
    print("=" * 68)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[cobot2 Runbook Server] Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
