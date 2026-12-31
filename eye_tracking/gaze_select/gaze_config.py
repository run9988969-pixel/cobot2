"""이 PC와 작업 환경에 맞춰 바꾸는 값. 다른 PC에서 쓸 때는 이 파일만 고치면 된다"""
from pathlib import Path

HOME = Path.home()

# ===== 파일 위치 =====
EYETRACK = HOME / "eyetrack"                    # adapters_gpu.py와 시선 모델이 있는 폴더 (eye_tracking/ 설치 안내 참고)
GAZE_PYTHON = EYETRACK / ".venv/bin/python"     # 시선 모델을 돌리는 파이썬
SAM2_MODEL = HOME / "yolo_world_test/sam2.1_b.pt"
# 손목 카메라 보정값 (TCP 기준 4x4, mm). 팀 파일(T_gripper2camera.npy)은 약 50 mm 어긋나서, 스캔 사진으로 다듬은 값을 씀.
# C-4조 로봇의 값이므로 카메라를 다시 붙였거나 다른 로봇이면 새로 구해야 함
HAND_EYE_FILE = Path(__file__).resolve().parent / "T_tcp_camera_refined.npy"

# ===== 웹캠 =====
WEBCAM = "C270"                 # 웹캠 이름 (번호는 꽂을 때마다 바뀜)
WEB_HFOV = 52.24                # 웹캠(1280x720)이 보는 좌우 폭 (도). 웹캠이나 해상도를 바꾸면 다시 재야 함

# ===== 로봇 =====
PREFIX = "/dsr01/dsr_controller2/"
TCP_NAME = "GripperDA_v2"       # 자세를 읽을 때 쓴 TCP. 다르면 시작하지 않음
