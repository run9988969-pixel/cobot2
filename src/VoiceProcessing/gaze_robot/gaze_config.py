"""이 PC와 작업 환경에 맞춰 바꾸는 값. 다른 PC에서 쓸 때는 이 파일만 고치면 된다"""
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent             # gaze_robot 폴더
VOICE = HERE.parent                                # VoiceProcessing 폴더

# ===== 파일 위치 =====
EYETRACK = VOICE / "eye-tracking/eye_tracking"     # 얼굴 찾기 모델과 파이썬 환경(.venv)이 있는 폴더
GAZE_PYTHON = EYETRACK / ".venv/bin/python"        # 시선 모델과 SAM 2를 돌리는 파이썬
SAM2_MODEL = VOICE / "model/sam2.1_b.pt"
GAZE_MODELS = EYETRACK / "models/unigaze_model"    # 시선 모델 가중치. 안에 models--UniGaze--UniGaze-models 폴더가 있어야 함
ROBOT_SETUP = HOME / "cobot2_ws/install/setup.bash"        # 로봇 메시지(dsr_msgs2)
TEAM_SETUP = HOME / "co_op_2_ws/cobot2/install/setup.bash"  # 팀 메시지(cobot2_msgs). HMI 작업 실행기를 함께 켤 때만 필요
HAND_EYE_FILE = HOME / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"   # 손목 카메라 보정값

# ===== 웹캠 =====
WEBCAM = "C270"                 # 받은 프로그램이 이 이름으로 찾는다. 바꾸려면 calib_ui.py 와 gaze_live.py 도 고쳐야 함

# ===== SAM 2 =====
SAM_LIMIT = 180.0               # 사진 한 장을 기다리는 시간 (초). 이 PC는 시선 화면과 함께 쓰면 켤 때 약 90초, 사진당 약 26초 (원래 제한 12초)
