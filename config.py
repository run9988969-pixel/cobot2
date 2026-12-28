"""설정 모음: 값은 여기에서만 바꾸기 (화면과 로봇이 같은 값을 사용)"""
from pathlib import Path

BASE = Path(__file__).resolve().parent      # 모델과 결과가 있는 폴더

# ===== 토픽 =====
COLOR_TOPIC = "/camera/color/image_raw"
DEPTH_TOPIC = "/camera/aligned_depth_to_color/image_raw"
INFO_TOPIC = "/camera/color/camera_info"
USE_COMPRESSED = True   # True: 압축 영상 받기 (통신량이 적음) / False: 원본(raw) 받기
RESULT_TOPIC = "/selected_object"      # 최종 점을 내보낼 토픽

# ===== 물체 찾기 =====
TARGETS = ["pineapple", "kiwi", "watermelon", "hammer", "screwdriver", "wrench", "apple", "banana", "orange", "cup",
           "bottle", "cell phone", "computer mouse", "keyboard", "monitor",
           "book", "scissors", "box"]     # 먼저 찾을 이름 (영어)
WORLD_CONF = 0.15       # YOLO-World 확신 기준 (15%)
ALL_CONF = 0.25         # YOLOE 확신 기준 (25%)
SAM_SIZE = 1024         # 느리면 640 (빨라지지만 작은 물체에 약함)
ROTATE = True           # 기존 방식(빨강)에서 True: 잡기 좋은 방향 찾기 / False: 돌리지 않음

# ===== 잡을 수 있는 물체 (화면과 로봇이 함께 사용) =====
MIN_HEIGHT = 12         # 작업대에서 이보다 낮으면 집지 않음 (mm)
MIN_WIDTH = 5           # 이보다 좁으면 집지 않음 (mm)
MAX_WIDTH = 95          # 이보다 넓으면 집지 않음 (mm)
MAX_BLOCK = 5           # 손가락 자리에 이보다 높은 것이 있으면 집지 않음 (mm)

# ===== 최종 점 고르기 =====
WEIGHTS = dict(center=40, side=25, ai=25, edge=10)  # 무게중심, 나란한 면, Cornell, 가장자리
KEEP = 10               # 새 후보가 이만큼 더 높을 때만 바꾸기 (점)
MAX_TILT = 30           # 옆면이 이만큼 기울면 '나란한 면' 0점 (도)
EDGE = 15               # 물체 끝에서 이만큼 떨어지면 '가장자리' 만점 (mm)
CANDIDATES = 20         # Cornell에서 뽑을 후보 수

# ===== 로봇 (바꾸면 실제 움직임이 달라짐) =====
FLOOR_Z = 99            # 강의 샘플 캘리브레이션으로 계산한 작업대 높이 (mm)
TCP_NAME = "GripperDA_v2"
CALIBRATION = Path.home() / "cobot2_ws/src/cobot2/robot_control/resource/T_gripper2camera.npy"
SPEED, SLOW = 30, 10    # 이동 속도, 내려갈 때 속도 (mm/s)
GRIP_DEPTH = 75         # 물체 윗면에서 손가락이 내려가는 깊이 (mm)
FLOOR_GAP = 8           # 작업대에서 최소한 띄울 높이 (mm)
ASK = False             # True로 바꾸면 단계마다 y를 물어봄
CLEARANCE = 80          # 물체 위에서 멈추는 높이 (mm)
LIFT = 100              # 들어 올리는 높이 (mm)
GRIP_FORCE = 100        # 잡는 힘 (100 = 10 N)
MAX_PUSH = 15           # 내려가다 이만큼 힘이 변하면 멈춤 (N)
AREA_X, AREA_Y = (200, 650), (-350, 350)     # 로봇이 가도 되는 범위 (mm)
