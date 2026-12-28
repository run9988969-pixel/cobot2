#!/usr/bin/env bash
# ROS 2 DDS / Workspace environment switcher for cobot2 (source this file, do not execute).
#
# Usage:
#   source scripts/ros_env.sh local   [DOMAIN_ID]          # Isolated single-PC (Gazebo / Mock / single-PC real HW)
#   source scripts/ros_env.sh unicast [DOMAIN_ID] [XML]    # Multi-PC on shared robot switch/router (AllowMulticast=false)
#   source scripts/ros_env.sh lan     [DOMAIN_ID] [XML]    # Multi-PC LAN using cyclonedds.xml (legacy multicast template)
#   source scripts/ros_env.sh status                       # Show active ROS 2 / DDS settings

if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
  echo "[cobot2 ros_env] Please source this script: source scripts/ros_env.sh local" >&2
  exit 1
fi

_COBOT2_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_COBOT2_WS_ROOT="$(cd "${_COBOT2_SCRIPT_DIR}/.." && pwd)"
_COBOT2_MODE="${1:-local}"
_COBOT2_DOMAIN="${2:-}"
_COBOT2_XML="${3:-}"

_cobot2_source_ws() {
  if [[ -f /opt/ros/jazzy/setup.bash ]]; then
    # shellcheck disable=SC1091
    source /opt/ros/jazzy/setup.bash
  fi
  if [[ -f "${HOME}/cobot2_ws/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${HOME}/cobot2_ws/install/setup.bash"
  fi
  if [[ -f "${_COBOT2_WS_ROOT}/install/setup.bash" ]]; then
    # shellcheck disable=SC1091
    source "${_COBOT2_WS_ROOT}/install/setup.bash"
  fi
  export COBOT2_WS_ROOT="${_COBOT2_WS_ROOT}"
  export COBOT2_BAG_DIR="${COBOT2_BAG_DIR:-${_COBOT2_WS_ROOT}/bag}"
}

case "${_COBOT2_MODE}" in
  local|localhost|sim)
    _cobot2_source_ws
    unset CYCLONEDDS_URI
    export ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
    if [[ -n "${_COBOT2_DOMAIN}" ]]; then
      export ROS_DOMAIN_ID="${_COBOT2_DOMAIN}"
    fi
    echo "[cobot2 ros_env] LOCAL mode enabled (ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST, CYCLONEDDS_URI unset, ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, BAG_DIR=${COBOT2_BAG_DIR})"
    ;;
  unicast)
    _cobot2_source_ws
    export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
    if [[ -n "${_COBOT2_DOMAIN}" ]]; then
      export ROS_DOMAIN_ID="${_COBOT2_DOMAIN}"
    fi
    if [[ -n "${_COBOT2_XML}" && -f "${_COBOT2_XML}" ]]; then
      export CYCLONEDDS_URI="file://${_COBOT2_XML}"
    elif [[ -f "${HOME}/.config/cyclonedds/cyclonedds_unicast.xml" ]]; then
      export CYCLONEDDS_URI="file://${HOME}/.config/cyclonedds/cyclonedds_unicast.xml"
    else
      export CYCLONEDDS_URI="file://${_COBOT2_WS_ROOT}/config/cyclonedds/cyclonedds_unicast.xml"
    fi
    echo "[cobot2 ros_env] UNICAST mode enabled (AllowMulticast=false, CYCLONEDDS_URI=${CYCLONEDDS_URI}, ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, BAG_DIR=${COBOT2_BAG_DIR})"
    ;;
  lan|multi|real)
    _cobot2_source_ws
    export ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET
    if [[ -n "${_COBOT2_DOMAIN}" ]]; then
      export ROS_DOMAIN_ID="${_COBOT2_DOMAIN}"
    fi
    if [[ -n "${_COBOT2_XML}" && -f "${_COBOT2_XML}" ]]; then
      export CYCLONEDDS_URI="file://${_COBOT2_XML}"
    elif [[ -f "${HOME}/.config/cyclonedds/cyclonedds.xml" ]]; then
      export CYCLONEDDS_URI="file://${HOME}/.config/cyclonedds/cyclonedds.xml"
    else
      export CYCLONEDDS_URI="file://${_COBOT2_WS_ROOT}/config/cyclonedds/cyclonedds.xml"
    fi
    echo "[cobot2 ros_env] LAN mode enabled (ROS_AUTOMATIC_DISCOVERY_RANGE=SUBNET, CYCLONEDDS_URI=${CYCLONEDDS_URI}, ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}, BAG_DIR=${COBOT2_BAG_DIR})"
    echo "[cobot2 ros_env] NOTE: On a switch/router shared with M0609/RG2, prefer 'local' (single PC) or 'unicast' (multi-PC) to prevent multicast flooding."
    ;;
  status)
    echo "ROS_DISTRO=${ROS_DISTRO:-<unset>}"
    echo "ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
    echo "RMW_IMPLEMENTATION=${RMW_IMPLEMENTATION:-<default>}"
    echo "ROS_AUTOMATIC_DISCOVERY_RANGE=${ROS_AUTOMATIC_DISCOVERY_RANGE:-<default>}"
    echo "CYCLONEDDS_URI=${CYCLONEDDS_URI:-<unset>}"
    echo "COBOT2_WS_ROOT=${COBOT2_WS_ROOT:-<unset>}"
    echo "COBOT2_BAG_DIR=${COBOT2_BAG_DIR:-<unset>}"
    ;;
  *)
    echo "[cobot2 ros_env] Unknown mode '${_COBOT2_MODE}'. Use: local | unicast | lan | status" >&2
    return 1
    ;;
esac
