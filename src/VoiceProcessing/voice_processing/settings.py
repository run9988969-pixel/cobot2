"""설정 모듈. 바꿀 수 있는 값은 모두 여기에 있다."""
import os
from pathlib import Path

from dotenv import load_dotenv

# 통신
COMMAND_TOPIC = "/voice/command"        # 로봇 명령 번호를 보내는 토픽
THIS_TOPIC = "/voice/this"              # 이거, 그거, 저거를 들으면 true 를 보내는 토픽
KEYWORD_TOPIC = "/voice/keyword"        # 추출한 키워드를 보내는 토픽
TEXT_INPUT_TOPIC = "/voice/text_input"  # 마이크 대신 문장을 넣어 시험하는 토픽

# 로봇 명령. 번호는 msg/VoiceCommand.msg 와 맞춘다.
#   spoken    그대로 말하거나 뒤에 줘, 주세요, 라 등이 붙는 말 (옮겨, 옮겨줘)
#   stem      뒤에 세요, 자 등이 붙는 말 (옮기세요)
#   with_ask  줘, 주세요 등이 꼭 붙어야 하는 말 (갖다줘)
COMMANDS = {
    "옮겨줘": {"number": 1, "spoken": ["옮겨", "옴겨"], "stem": ["옮기"]},
    "눌러줘": {"number": 2, "spoken": ["눌러"], "stem": ["누르"]},
    "가져와줘": {"number": 3, "spoken": ["가져와", "가지고 와"], "stem": ["가져오", "가지고 오"],
             "with_ask": ["가져다", "갖다"]},
}

# 사진에서 가리키는 객체를 옮기는 방향 말. 뒤에 쪽, 으로, 이동해줘 등이 붙어도 된다.
# 이름(위, 아래, 왼쪽, 오른쪽)은 picture_point/move_point.py 와 맞춘다.
DIRECTIONS = {
    "위": ["위", "윗", "상단"],
    "아래": ["아래", "아랫", "밑", "하단"],
    "왼쪽": ["왼", "좌측"],
    "오른쪽": ["오른", "우측"],
}

# 소음 때문에 자주 잘못 듣는 말. 로그에서 새로 보이면 추가한다.
HEARD_AS = {"밑으로": ["삐트로", "미트로", "믿으로", "미뜨로", "밋으로", "및으로", "미드로", "민으로"]}

# 뽑을 키워드
TOOLS = ["hammer", "screwdriver", "wrench"]
POSITIONS = ["pos1", "pos2", "pos3"]

# 마이크
SAMPLE_RATE = 16000
FRAME = 1280                    # 한 번에 읽는 샘플 수 (0.08초)
FRAME_SECONDS = FRAME / SAMPLE_RATE

# 호출어
WAKEUP_MODEL = "hello_rokey_8332_32.tflite"
WAKEUP_THRESHOLD = 0.3
WAKEUP_TAIL_SECONDS = 0.3       # 호출어 끝소리가 문장에 섞이지 않게 건너뛰는 시간

# 실시간 글자 (이 컴퓨터 안에서 처리)
LIVE_MODEL = "vosk-model-small-ko-0.22"

# 조작용 말
START_WORDS = ["스타트", "start"]
STOP_WORDS = ["스톱", "스탑", "stop"]

# 말소리 판정
SPEECH_THRESHOLD = 0.5          # 말소리일 확률이 이 값을 넘으면 말하는 중
# 옆 사람 말소리나 소음은 빼고 마이크 가까이에서 말한 것만 듣는다. 주변 소음 크기의 몇 배인지로 정한다.
START_RATIO = 3.0               # 이만큼 커야 말하기 시작한 것으로 본다. 작게 말하려면 낮춘다
KEEP_RATIO = 2.0                # 말하는 도중에는 이만큼만 커도 이어진 것으로 본다
SPEECH_HOLD_SECONDS = 0.3       # 단어 사이의 짧은 틈은 말하는 중으로 본다
MIN_SPEECH_SECONDS = 0.09       # 이보다 짧으면 잡음으로 보고 버린다. "위", "밑"은 0.1~0.2초다

# 듣기와 녹음
LISTEN_TIMEOUT_SECONDS = 60.0   # 듣는 중에 이만큼 말이 없으면 자동으로 멈춘다
PRE_ROLL_SECONDS = 0.5          # 첫소리가 잘리지 않게 말하기 직전부터 녹음한다
END_SILENCE_SECONDS = 1.2       # 이만큼 조용하면 한 문장이 끝난 것으로 본다
MAX_RECORD_SECONDS = 15.0
TAIL_SECONDS = 0.25             # 말이 끝난 뒤의 소음은 이만큼만 남긴다. 길면 Whisper 가 없는 말을 지어낸다

# OpenAI
STT_MODEL = "whisper-1"
STT_LANGUAGE = "ko"             # 짧은 말을 다른 언어로 잘못 듣지 않게 한다
KEYWORD_MODEL = "gpt-4o"
API_TIMEOUT_SECONDS = 30

RETRY_SECONDS = 3.0             # 마이크 오류 뒤 다시 시도하는 간격


def project_dir():
    """소스 폴더(package.xml 이 있는 곳). 설치본에서 실행하면 워크스페이스의 src 에서 찾는다."""
    for parent in Path(__file__).resolve().parents:
        for folder in (parent, parent / "src" / "VoiceProcessing"):
            if (folder / "package.xml").is_file() and (folder / "voice_processing").is_dir():
                return folder
    return None


def log_dir():
    override = os.environ.get("VOICE_LOG_DIR")
    if override:
        return Path(override).expanduser()
    return (project_dir() or Path.home() / ".ros" / "voice_processing") / "logs"


def load_api_key():
    """OPENAI_API_KEY 를 돌려준다. 이미 설정된 환경 변수가 .env 보다 우선한다."""
    override = os.environ.get("VOICE_ENV_FILE")
    folder = project_dir()
    if override:
        load_dotenv(dotenv_path=Path(override).expanduser())
    elif folder:
        load_dotenv(dotenv_path=folder / ".env")
    key = os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY 가 없습니다. .env 파일에 키를 넣어 주세요.")
    return key


def resource_path(name):
    """resource 폴더에 있는 파일의 절대 경로."""
    folder = project_dir()
    if folder and (folder / "resource" / name).exists():
        return str(folder / "resource" / name)
    from ament_index_python.packages import get_package_share_directory
    return str(Path(get_package_share_directory("voice_processing")) / "resource" / name)
