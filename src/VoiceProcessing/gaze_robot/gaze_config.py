"""파일 위치와 작업 환경에 맞춘 값. 위치는 이 폴더를 기준으로 잡거나 저절로 찾으므로 PC마다 고칠 필요가 없다"""
import os
from pathlib import Path

HOME = Path.home()
HERE = Path(__file__).resolve().parent             # gaze_robot 폴더
VOICE = HERE.parent                                # VoiceProcessing 폴더



def find_setup(package, override, *usual):
    """ROS2 패키지가 있는 워크스페이스의 setup.bash 찾기. 못 찾으면 None
    순서: 환경 변수 override → 팀이 정한 위치 → 지금 불러온 환경 → 홈 폴더 안의 다른 워크스페이스"""
    if os.environ.get(override):
        return Path(os.environ[override]).expanduser()
    loaded = [Path(p) for p in os.environ.get("AMENT_PREFIX_PATH", "").split(":") if p]
    loaded = [p.parent if p.name == package else p for p in loaded if (p / "share" / package).is_dir()]
    for folder in (*usual, *loaded, *sorted(HOME.glob("*/install")), *sorted(HOME.glob("*/*/install"))):
        built = any((folder / part / package).is_dir() for part in ("share", f"{package}/share"))
        if built and (folder / "setup.bash").is_file():
            return folder / "setup.bash"
    return None


# ===== 파일 위치 =====
EYETRACK = VOICE / "eye-tracking/eye_tracking"     # 얼굴 찾기 모델과 파이썬 환경(.venv)이 있는 폴더
GAZE_PYTHON = EYETRACK / ".venv/bin/python"        # 시선 모델과 SAM 2를 돌리는 파이썬
SAM2_MODEL = VOICE / "model/sam2.1_b.pt"
GAZE_MODELS = EYETRACK / "models/unigaze_model"    # 시선 모델 가중치. 안에 models--UniGaze--UniGaze-models 폴더가 있어야 함
# 로봇 메시지(dsr_msgs2)와 팀 메시지(cobot2_msgs). 팀 메시지는 HMI 작업 실행기를 함께 켤 때만 필요
ROBOT_SETUP = find_setup("dsr_msgs2", "GAZE_ROBOT_SETUP", HOME / "cobot2_ws/install")
TEAM_SETUP = find_setup("cobot2_msgs", "GAZE_TEAM_SETUP", VOICE.parent.parent / "install", HOME / "co_op_2_ws/cobot2/install")

# ===== 웹캠 =====
WEBCAM = "C270"                 # 받은 프로그램이 이 이름으로 찾는다. 바꾸려면 calib_ui.py 와 gaze_live.py 도 고쳐야 함

# ===== SAM 2 =====
SAM_LIMIT = 180.0               # 사진 한 장을 기다리는 시간 (초). 이 PC는 시선 화면과 함께 쓰면 켤 때 약 90초, 사진당 약 26초 (원래 제한 12초)
