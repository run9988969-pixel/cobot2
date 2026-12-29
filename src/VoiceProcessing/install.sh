#!/usr/bin/env bash
# 다른 PC 에 설치하는 스크립트 (Ubuntu 24.04, ROS2 Jazzy). 여러 번 실행해도 된다.
#
#   ./install.sh              음성 프로그램까지 모두 설치
#   ./install.sh --receiver   명령을 받기만 하는 PC. 메시지 패키지만 빌드
#   ./install.sh --check      설치하지 않고 상태만 확인
set -eo pipefail

MODE="${1:-all}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"
MODEL=vosk-model-small-ko-0.22
MODEL_MD5=fa8029a173787a159e0e72fe6135f890
MODEL_URL="https://alphacephei.com/vosk/models/$MODEL.zip"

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
}

BASE=(python3-colcon-common-extensions ros-jazzy-rosidl-default-generators ros-jazzy-rmw-cyclonedds-cpp)
case "$MODE" in
    all)
        check_place
        say "시스템 패키지"
        apt_install "${BASE[@]}" python3-pip python3-pyqt5 python3-opencv python3-numpy python3-scipy \
            libportaudio2 fonts-noto-cjk curl
        install_python
        install_model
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
        sed -n '2,6p' "${BASH_SOURCE[0]}" | sed 's/^# \?//'
        exit 1 ;;
esac
