#!/usr/bin/env bash
# 다른 PC 에 설치하는 스크립트 (Ubuntu 24.04, ROS2 Jazzy). 여러 번 실행해도 된다.
#
#   ./install.sh              음성 프로그램 설치
#   ./install.sh --vision     사진과 gaze_robot 탭에 필요한 모델과 파이썬 환경도 설치 (약 5~8GB 받음)
#   ./install.sh --receiver   명령을 받기만 하는 PC. 메시지 패키지만 빌드
#   ./install.sh --check      설치하지 않고 상태만 확인
set -eo pipefail

MODE="${1:-all}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"
MODEL=vosk-model-small-ko-0.22
MODEL_MD5=fa8029a173787a159e0e72fe6135f890
MODEL_URL="https://alphacephei.com/vosk/models/$MODEL.zip"

# 사진과 시선에 쓰는 것. 폴더 위치는 모두 이 스크립트를 기준으로 잡는다.
EYE="$HERE/eye-tracking/eye_tracking"
VPY="$EYE/.venv/bin/python"
GAZE_COMMIT=d3f8335cd4b7d249adbc32389986ce49b52f6f72
GAZE_DIR="$EYE/models/unigaze_model/models--UniGaze--UniGaze-models"
CLIP_ZIP=https://github.com/ultralytics/CLIP/archive/16be45c7062240d445cce764f2afd9454a91ef7e.zip
UNIGAZE_ZIP=https://github.com/ut-vision/UniGaze/archive/9c240fbe33f3d6146970a77b7c8fa06a7e60019e.zip#subdirectory=unigaze_easy
CLIP_SHA=40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af
# 설명 | 놓을 곳 | SHA-256 | 공식 배포처
VISION_FILES=(
"SAM 2 모델 (162MB)|$HERE/model/sam2.1_b.pt|f1a9cf2dd69d84bb463b5ad98246d03e2d47a130a9295db0ec967e6cd95e2e47|https://github.com/ultralytics/assets/releases/download/v8.4.0/sam2.1_b.pt"
"이름 붙이기 모델 CLIP (354MB)|$HERE/model/clip-vit-b-32.pt|$CLIP_SHA|https://openaipublic.azureedge.net/clip/models/$CLIP_SHA/ViT-B-32.pt"
"얼굴 찾기 모델 (4MB)|$EYE/face_landmarker.task|64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff|https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task"
"얼굴 모양 파일|$EYE/models/face_geometry/canonical_face_model.obj|8bac80443397e113f41a8b565ea72c59390bc031d9defab289dba7bc0c54e618|https://raw.githubusercontent.com/google-ai-edge/mediapipe/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj"
"시선 모델 UniGaze-B (346MB, 비상업용)|$GAZE_DIR/snapshots/$GAZE_COMMIT/unigaze_b16_joint.safetensors|2580d707b1395840ecabe7906e2cb35705f38c4ddb0be9c3c38ebb2d5546ffb8|https://huggingface.co/UniGaze/UniGaze-models/resolve/$GAZE_COMMIT/unigaze_b16_joint.safetensors"
)

say()  { printf '\n\033[1;36m== %s\033[0m\n' "$*"; }
ok()   { printf '  \033[32m[OK]\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m[!!]\033[0m %s\n' "$*"; PROBLEMS=$((PROBLEMS + 1)); }
stop() { printf '\n\033[1;31m멈춤: %s\033[0m\n' "$*" >&2; exit 1; }

apt_install() {  # 없는 것만 설치한다
    local missing=() package
    for package in "$@"; do
        [ "$(dpkg-query -W -f='${db:Status-Status}' "$package" 2>/dev/null)" = installed ] ||
            missing+=("$package")
    done
    if [ ${#missing[@]} -eq 0 ]; then ok "시스템 패키지는 이미 있음"; return; fi
    echo "  설치할 것: ${missing[*]}"
    local sudo=sudo
    [ "$(id -u)" -eq 0 ] && sudo=
    $sudo apt-get update
    $sudo apt-get install -y --no-install-recommends "${missing[@]}"
}

check_place() {
    [ "$(basename "$(dirname "$HERE")")" = src ] ||
        stop "이 폴더를 워크스페이스의 src 안에 두고 실행해 주세요. 예: ~/ws/src/VoiceProcessing"
    [ -f /opt/ros/jazzy/setup.bash ] ||
        stop "ROS2 Jazzy 가 없습니다. https://docs.ros.org/en/jazzy/Installation.html 을 보고 먼저 설치해 주세요."
}

pip_install() { python3 -m pip install --user --break-system-packages "$@"; }

install_python() {
    say "파이썬 패키지"
    pip_install -r "$HERE/requirements.txt" requests scikit-learn tqdm
    # openwakeword 가 요구하는 tflite-runtime 은 Python 3.12 용이 없어서 빼고 설치한다.
    pip_install --no-deps openwakeword==0.6.0
    if ! python3 -c "import tflite_runtime.interpreter" 2>/dev/null; then
        local folder
        folder="$(python3 -m site --user-site)/tflite_runtime"
        mkdir -p "$folder"
        touch "$folder/__init__.py"
        echo "from ai_edge_litert.interpreter import Interpreter" > "$folder/interpreter.py"
        ok "tflite_runtime 대신 ai-edge-litert 를 연결함"
    fi
    python3 -c "import openwakeword.utils as u; u.download_models()"
}

install_model() {
    say "실시간 글자 모델 (약 87MB)"
    if [ -d "$HERE/resource/$MODEL" ]; then ok "이미 있음"; return; fi
    local work="$HERE/resource/.download"
    mkdir -p "$work"
    # 중간에 끊겨도 다시 실행하면 이어 받는다.
    curl -fL --retry 5 -C - -o "$work/model.zip" "$MODEL_URL" || stop "모델을 받지 못했습니다. 다시 실행하면 이어 받습니다."
    if ! echo "$MODEL_MD5  $work/model.zip" | md5sum -c --quiet; then
        rm -f "$work/model.zip"
        stop "받은 모델 파일이 손상됐습니다. 다시 실행해 주세요."
    fi
    python3 -I -m zipfile -e "$work/model.zip" "$work/out"
    mv "$work/out/$MODEL" "$HERE/resource/$MODEL"
    rm -rf "$work"
}

fetch() {  # fetch 설명 놓을곳 해시 주소. 이미 있는 파일은 건드리지 않고, 끊기면 다음에 이어 받는다
    if [ -f "$2" ]; then ok "$1: 이미 있음"; return; fi
    echo "  받는 중: $1"
    mkdir -p "$(dirname "$2")"
    curl -fL --retry 5 -C - -o "$2.part" "$4" || stop "$1 을 받지 못했습니다. 다시 실행하면 이어 받습니다."
    if ! echo "$3  $2.part" | sha256sum -c --quiet; then
        rm -f "$2.part"
        stop "받은 파일이 원본과 다릅니다: $1. 다시 실행해 주세요."
    fi
    mv "$2.part" "$2"
    ok "$1"
}

install_vision() {
    local free line name file sha url
    free="$(df -Pk "$HERE" | awk 'NR==2 {print int($4 / 1048576)}')"
    [ -x "$VPY" ] || [ "$free" -ge 15 ] || stop "디스크가 모자랍니다. 15GB 이상 비워 주세요 (지금 ${free}GB)."

    say "사진과 시선 모델"
    echo "  시선 모델 UniGaze 는 비상업용 라이선스입니다: https://huggingface.co/UniGaze/UniGaze-models"
    for line in "${VISION_FILES[@]}"; do
        IFS='|' read -r name file sha url <<< "$line"
        fetch "$name" "$file" "$sha" "$url"
    done
    mkdir -p "$GAZE_DIR/refs"
    printf %s "$GAZE_COMMIT" > "$GAZE_DIR/refs/main"

    say "사진과 시선용 파이썬 환경"
    # 시스템 파이썬과 ROS 의 패키지가 섞이지 않게 따로 만든다.
    (
        unset PYTHONPATH PYTHONHOME
        # 이 괄호 안에서는 set -e 가 듣지 않으므로 실패할 때마다 직접 끝낸다
        [ -x "$VPY" ] || python3 -m venv "$EYE/.venv" || exit 1
        if ! "$VPY" -c "import torch, torchvision" 2>/dev/null; then
            local gpu torch
            gpu="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | sort -n | head -1 || true)"
            case "$gpu" in
                [0-9]*)
                    if [ "${gpu%%.*}" -ge 12 ]; then    # RTX 50 이후는 cu126 으로 돌지 않는다
                        torch=(torch==2.16.0 torchvision==0.29.2)
                    else
                        torch=(torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cu126)
                    fi ;;
                *)
                    echo "  NVIDIA 그래픽카드를 찾지 못해 CPU 용으로 설치합니다. 매우 느립니다."
                    torch=(torch==2.14.1 torchvision==0.29.1 --index-url https://download.pytorch.org/whl/cpu) ;;
            esac
            "$VPY" -m pip install "${torch[@]}" || exit 1
        fi
        "$VPY" -m pip install -r "$HERE/requirements-vision.txt" || exit 1
        # 요구하는 버전이 예전 것이라 그대로 두면 위에서 맞춘 버전이 바뀐다.
        "$VPY" -m pip install --no-deps "$CLIP_ZIP" "$UNIGAZE_ZIP" || exit 1
    ) || stop "파이썬 패키지를 설치하지 못했습니다. 위의 오류를 확인하고 다시 실행해 주세요."

    say "지도용 파이썬 패키지"
    if python3 -c "import open3d" 2>/dev/null; then ok "open3d: 이미 있음"
    else pip_install open3d==0.20.0 numpy==1.26.4 scipy==1.11.4; fi
}

make_env() {
    say "OpenAI API 키"
    if [ ! -f "$HERE/.env" ]; then
        (umask 077; cp "$HERE/.env.example" "$HERE/.env")
        ok ".env 파일을 만들었음"
    fi
}

build() {
    say "빌드"
    "$HERE/build.sh" "$@"
}

check_vision() {  # 음성만 쓰면 없어도 되므로 해결할 것으로 세지 않는다
    say "사진과 gaze_robot 탭 (선택)"
    local line name file count=0 text
    lack() { printf '  \033[33m[--]\033[0m %s\n' "$*"; count=$((count + 1)); }
    for line in "${VISION_FILES[@]}"; do
        IFS='|' read -r name file _ <<< "$line"
        if [ -f "$file" ]; then ok "$name"; else lack "$name 없음: ${file#"$HERE"/}"; fi
    done
    if (unset PYTHONHOME; PYTHONPATH="$HERE/picture_point/lib" "$VPY" -c "
import clip, cv2, mediapipe, torch, ultralytics, unigaze") > /dev/null 2>&1
    then ok "사진과 시선용 파이썬 환경"; else lack "사진과 시선용 파이썬 환경 없음: ${VPY#"$HERE"/}"; fi
    if python3 -c "import open3d" > /dev/null 2>&1; then ok "open3d"; else lack "open3d 없음"; fi
    [ "$count" -eq 0 ] || echo "  ./install.sh --vision 을 실행하면 위의 [--] 가 준비됩니다."
    text="$(cd "$HERE" && python3 -c "
from gaze_robot.gaze_panel import missing_things
print('\n'.join(t for t in missing_things() if t.startswith(('웹캠', '로봇 메시지'))))" 2>/dev/null || true)"
    [ -z "$text" ] || while read -r line; do lack "직접 준비: $line"; done <<< "$text"
}

check() {
    say "확인"
    PROBLEMS=0
    source /opt/ros/jazzy/setup.bash
    [ -f "$WS/install/setup.bash" ] && source "$WS/install/setup.bash"
    if python3 -c "from voice_command_msgs.msg import VoiceCommand" 2>/dev/null
    then ok "메시지 패키지"; else bad "메시지 패키지가 빌드되지 않았음"; fi
    if [ "$1" != receiver ]; then
        local module
        for module in PyQt5.QtWidgets cv2 sounddevice openai langchain_openai dotenv \
                      openwakeword.model tflite_runtime.interpreter vosk; do
            if python3 -c "import $module" 2>/dev/null
            then ok "$module"; else bad "$module 를 불러올 수 없음"; fi
        done
        if [ "$(ros2 pkg prefix voice_processing 2>/dev/null)" = "$WS/install/voice_processing" ]
        then ok "음성 프로그램"; else bad "음성 프로그램이 빌드되지 않았음"; fi
        if [ -d "$HERE/resource/$MODEL" ]
        then ok "실시간 글자 모델"; else bad "실시간 글자 모델이 없음"; fi
        if grep -qE '^OPENAI_API_KEY=.*sk-' "$HERE/.env" 2>/dev/null
        then ok "OpenAI API 키"; else bad "$HERE/.env 에 OpenAI API 키를 넣어 주세요"; fi
        if python3 -c "import sounddevice as s; s.query_devices(kind='input')" 2>/dev/null
        then ok "마이크"; else bad "마이크를 찾지 못했음"; fi
    fi
    echo "  ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-기본값} (통신할 PC 끼리 같아야 함)"
    [ "$PROBLEMS" -eq 0 ] || echo "  해결할 것: ${PROBLEMS}개"
    [ "$1" = receiver ] || check_vision
}

BASE=(python3-colcon-common-extensions ros-jazzy-rosidl-default-generators ros-jazzy-rmw-cyclonedds-cpp)
case "$MODE" in
    all|--vision)
        check_place
        say "시스템 패키지"
        apt_install "${BASE[@]}" python3-pip python3-pyqt5 python3-opencv python3-numpy python3-scipy \
            libportaudio2 fonts-noto-cjk curl
        [ "$MODE" = all ] || apt_install python3-venv libgl1 libegl1 libgomp1
        install_python
        install_model
        [ "$MODE" = all ] || install_vision
        make_env
        build
        check all
        say "실행 방법"
        echo "  source $WS/install/setup.bash"
        echo "  ros2 launch voice_processing voice.launch.py" ;;
    --receiver)
        check_place
        say "시스템 패키지"
        apt_install "${BASE[@]}"
        build --msg
        check receiver
        say "받아 보기"
        echo "  source $WS/install/setup.bash"
        echo "  ros2 topic echo /voice/command" ;;
    --check)
        check_place
        check all ;;
    *)
        sed -n '2,7p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
        exit 1 ;;
esac
