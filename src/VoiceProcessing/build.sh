#!/usr/bin/env bash
# 메시지 패키지(msg/)와 음성 프로그램을 빌드한다.
#
#   ./build.sh          둘 다
#   ./build.sh --msg    메시지 패키지만
#
# colcon 은 패키지 폴더 안에 있는 다른 패키지를 찾지 않아서 msg/ 위치를 따로 알려 준다.
set -eo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WS="$(cd "$HERE/../.." && pwd)"
PACKAGES=(voice_command_msgs voice_processing)
[ "${1:-}" = --msg ] && PACKAGES=(voice_command_msgs)
source /opt/ros/jazzy/setup.bash
cd "$WS"
colcon build --base-paths "$HERE" "$HERE/msg" --packages-select "${PACKAGES[@]}"
