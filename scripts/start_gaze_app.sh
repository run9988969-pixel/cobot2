#!/usr/bin/env bash
# 아이트래킹 앱(시선과 음성)을 켠다. 이 PC에 작업 실행기가 없으면 먼저 따로 된 터미널에서 켠다.
#
#   scripts/start_gaze_app.sh [시선 자료 폴더] [시선 모델이 있는 파이썬] [unicast|local] [도메인 번호]
#
# 생략한 것은 이 PC의 설정 파일 ~/.config/cobot2/gaze_app.env에서 읽는다. 견본: config/gaze_app.env.example
# 설정 파일에 호출어 모델이 있으면 음성도 함께 켠다. 음성 노드가 이미 있으면 새로 켜지 않는다(둘이면 같은 말이 두 번 나간다).
#
# 기본은 unicast 4: 여러 PC가 로봇을 함께 쓰는 설정이다. local로 켠 로봇은 다른 PC에서 보이지 않는다.
# 작업 실행기를 켜는 것만으로는 로봇이 움직이지 않는다. 앱을 꺼도 작업 실행기는 남아서 로봇을 멈출 수 있다.
# 통신 설정이 다르거나 시뮬레이션이 섞여 있으면 아무것도 켜지 않고 이유를 알려 준다. 로봇이 꺼져 있으면 앱만 켠다.

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TITLE="작업 실행기 (로봇을 쓰는 동안 닫지 마세요)"

if [[ "$1" == "--executor" ]]; then             # 새 터미널 안에서
  source "$HERE/ros_env.sh" "$2" "$3"
  echo "== $TITLE =="
  ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=false
  read -r -p "작업 실행기가 꺼졌습니다. Enter를 누르면 창을 닫습니다. "
  exit
fi

GAZE_DATA="" GAZE_PYTHON="" WAKE_WORD_MODEL="" LIVE_TEXT_MODEL="" SPEECH_DIR="" MIC_DEVICE="" MIC_NEAR_PEAK="" OPENAI_KEY_FILE=""
SETTINGS="${COBOT2_GAZE_APP_ENV:-$HOME/.config/cobot2/gaze_app.env}"
# shellcheck disable=SC1090
[[ -f "$SETTINGS" ]] && source "$SETTINGS"
DATA="${1:-$GAZE_DATA}" PYTHON="${2:-$GAZE_PYTHON}" MODE="${3:-unicast}" DOMAIN="${4:-4}"
if [[ ! -d "$DATA" || ! -x "$PYTHON" || ! "$MODE" =~ ^(local|unicast)$ || ! "$DOMAIN" =~ ^[0-9]+$ ]]; then
  sed -n '4p' "${BASH_SOURCE[0]}" >&2
  exit 2
fi
source "$HERE/ros_env.sh" "$MODE" "$DOMAIN" || exit 1

tell() {  # 확인만 받는 알림
  echo -e "\n$1\n"
  if command -v zenity >/dev/null && [[ -n "${DISPLAY:-}${WAYLAND_DISPLAY:-}" ]]; then
    zenity --warning --no-markup --width=560 --title="아이트래킹" --text="$1" 2>/dev/null
  fi
}

nodes() { ros2 node list --no-daemon --spin-time 3 2>/dev/null; }

setting_of() {  # 켜져 있는 프로그램의 통신 설정
  local env
  env="$(tr '\0' '\n' <"/proc/$1/environ" 2>/dev/null)" || return
  local range uri id
  range="$(sed -n 's/^ROS_AUTOMATIC_DISCOVERY_RANGE=//p' <<<"$env")"
  uri="$(sed -n 's/^CYCLONEDDS_URI=//p' <<<"$env")"
  id="$(sed -n 's/^ROS_DOMAIN_ID=//p' <<<"$env")"
  if [[ -z "$uri" && "$range" == LOCALHOST ]]; then echo "local ${id:-0}"; else echo "unicast ${id:-0}"; fi
}

# 두 번 누르면 하나만 켠다. 앱이 끝날 때까지 잡고 있는다.
exec 9>"${XDG_RUNTIME_DIR:-/run/user/$UID}/cobot2_gaze_app.lock"
if ! flock -n 9; then
  tell "아이트래킹이 이미 켜져 있거나 켜지는 중입니다."
  exit 1
fi

echo "로봇과 작업 실행기를 확인하는 중입니다..."
wrong=""
while read -r pid name; do
  [[ -n "$pid" && "$(setting_of "$pid")" != "$MODE $DOMAIN" ]] && wrong+=$'\n'"  - $name: $(setting_of "$pid")"
done < <(
  for p in "bringup.launch.py:로봇 브링업" "/realsense2_camera_node :로봇 카메라" "cobot2_perception[./]segment_action_server_node:SAM 2 서버" \
           "cobot2_control/task_executor_node:작업 실행기" "cobot2_orchestrator/voice_gateway_node:음성 노드"; do
    pgrep -u "$UID" -f -- "${p%%:*}" | head -n 1 | sed "s/\$/ ${p#*:}/"
  done)
list="$(nodes)"

if [[ -n "$wrong" ]]; then
  tell "통신 설정이 다른 프로그램이 있어 앱에서 보이지 않습니다. 앱은 '$MODE $DOMAIN'입니다.
$wrong

이 프로그램들을 끄고, 터미널에서 아래 줄을 먼저 실행한 뒤 다시 켜세요.
source $HERE/ros_env.sh $MODE $DOMAIN"
  exit 1
elif grep -qE '/gz/|/gz_|_gz_|gazebo' <<<"$list"; then
  tell "시뮬레이션(Gazebo)이 같은 통신망에 있습니다. 시뮬레이션의 명령이 실제 로봇을 움직일 수 있어 앱을 켜지 않았습니다.

시뮬레이션을 끄거나, 시뮬레이션 쪽을 'source scripts/ros_env.sh local'로 다시 켠 뒤 앱을 다시 여세요."
  exit 1
elif grep -q '/cobot2_task_executor$' <<<"$list"; then
  if pgrep -u "$UID" -f 'cobot2_control/task_executor_node' >/dev/null; then
    echo "작업 실행기가 이미 켜져 있습니다."
  else
    tell "작업 실행기가 다른 컴퓨터에서 켜져 있습니다. 둘을 켜면 안 되므로 새로 켜지 않았습니다.

앱의 이동과 정지가 그 컴퓨터를 거칩니다. 그 작업 실행기가 이 로봇의 것인지 확인하고 쓰세요."
  fi
elif ! grep -q '/dsr01/dsr_controller2$' <<<"$list"; then
  tell "로봇 브링업이 꺼져 있어 작업 실행기를 켜지 않았습니다. 로봇 없이 앱만 엽니다.

로봇을 쓰려면 앱을 닫고, 로봇과 카메라를 켠 뒤(source $HERE/ros_env.sh $MODE $DOMAIN) 다시 여세요."
elif ! command -v gnome-terminal >/dev/null; then
  tell "새 터미널을 열 수 없습니다. 작업 실행기를 직접 켜 주세요.
ros2 launch cobot2_control cobot2_real_app.launch.py record_bag:=false"
else
  echo "작업 실행기를 새 터미널에서 켭니다. 로봇은 움직이지 않습니다."
  gnome-terminal --title="$TITLE" -- bash "$HERE/start_gaze_app.sh" --executor "$MODE" "$DOMAIN" 9>&-
  for _ in {1..10}; do                          # 약 40초까지
    ready="$(nodes | grep '/cobot2_task_executor$')"
    [[ -n "$ready" ]] && break
    sleep 1
  done
  if [[ -n "$ready" ]]; then
    echo "작업 실행기가 준비됐습니다."
  else
    tell "작업 실행기가 켜지지 않았습니다. '$TITLE' 터미널의 내용을 확인하세요. 앱은 열지만 로봇은 쓸 수 없습니다."
  fi
fi

voice=()
if [[ -n "$WAKE_WORD_MODEL" ]]; then
  missing=""
  for f in "$WAKE_WORD_MODEL" ${LIVE_TEXT_MODEL:+"$LIVE_TEXT_MODEL"} ${SPEECH_DIR:+"$SPEECH_DIR"}; do
    [[ -e "$f" ]] || missing+=$'\n'"  - $f"
  done
  if grep -q '/voice_gateway_node$' <<<"$list"; then
    echo "음성 노드가 이미 켜져 있어 그것을 씁니다."
  elif pgrep -u "$UID" -f 'voice_processing/voice_app' >/dev/null; then
    tell "예전 음성 프로그램이 켜져 있어 음성은 새로 켜지 않았습니다. 앱은 엽니다.

음성을 쓰려면 예전 음성 프로그램과 앱을 끄고 다시 켜세요."
  elif [[ -n "$missing" ]]; then
    tell "음성에 필요한 파일이 없어 음성은 켜지 않았습니다. 앱은 엽니다.
$missing

설정 파일: $SETTINGS"
  else
    if [[ -z "${OPENAI_API_KEY:-}" && -f "$OPENAI_KEY_FILE" ]]; then     # 키만 꺼낸다. 화면에는 쓰지 않는다
      # shellcheck disable=SC1090
      OPENAI_API_KEY="$(source "$OPENAI_KEY_FILE" >/dev/null 2>&1; printf %s "${OPENAI_API_KEY:-}")"
    fi
    [[ -n "${OPENAI_API_KEY:-}" ]] && export OPENAI_API_KEY || tell "OPENAI_API_KEY가 없어 마이크로 말한 것을 알아듣지 못합니다. 앱과 음성 노드는 켭니다."
    voice=(voice:=true "wake_word_model:=$WAKE_WORD_MODEL" ${LIVE_TEXT_MODEL:+"live_text_model:=$LIVE_TEXT_MODEL"} ${SPEECH_DIR:+"speech_dir:=$SPEECH_DIR"}
           ${MIC_DEVICE:+"mic_device:=$MIC_DEVICE"} ${MIC_NEAR_PEAK:+"mic_near_peak:=$MIC_NEAR_PEAK"})     # launch는 빈 값을 받지 않는다
  fi
fi

exec ros2 launch cobot2_gaze app.launch.py "data_dir:=$DATA" "python:=$PYTHON" "${voice[@]}"
