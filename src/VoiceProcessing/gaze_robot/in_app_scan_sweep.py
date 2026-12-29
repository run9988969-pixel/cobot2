"""음성 프로그램 안에서 scan_sweep.py 를 켤 때 거치는 파일 (gaze_panel.py 가 켠다). 원래 파일은 고치지 않는다.

음성 프로그램이 갑자기 꺼져도 로봇이 혼자 계속 움직이지 않게, Ctrl+C 를 누른 것과 같게 처리한다.
그때는 글을 받을 곳이 없으므로, print 때문에 정지 명령이 막히지 않게도 한다.
"""
import ctypes
import os
import runpy
import signal
import sys
from pathlib import Path

from in_window import Output, first_signal_only

PR_SET_PDEATHSIG = 1

if __name__ == "__main__":
    signal.signal(signal.SIGINT, first_signal_only)
    ctypes.CDLL(None).prctl(PR_SET_PDEATHSIG, signal.SIGINT)
    if os.getppid() == 1:
        sys.exit("음성 프로그램이 이미 꺼졌습니다")
    sys.stdout, sys.stderr = Output(sys.stdout), Output(sys.stderr)
    script = Path(os.environ.get("GAZE_SCAN_SCRIPT") or Path(__file__).resolve().parent / "robot_scan/scan_sweep.py")
    sys.path.insert(0, str(script.parent))
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
