#!/usr/bin/env bash
# Team CycloneDDS interactive setup script (workspace-path independent).
#
# Usage:
#   ./setup_cyclonedds.sh                                            # Interactive prompts
#   ./setup_cyclonedds.sh --unicast --peers <ip1,ip2> [--nic <NIC>]  # Unicast XML (~/.config/cyclonedds/cyclonedds_unicast.xml)
#   ./setup_cyclonedds.sh --nic <NIC_NAME> --peer <PEER_IP>          # Legacy cyclonedds.xml
#   ./setup_cyclonedds.sh --non-interactive                          # Defaults (autodetermine + multicast)

set -euo pipefail

NIC=""
PEERS_RAW=""
ALLOW_MULTICAST="true"
UNICAST_MODE="false"
NON_INTERACTIVE="false"
TARGET_DIR="${HOME}/.config/cyclonedds"
TARGET_FILE=""
NO_DAEMON_RESTART="false"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --nic)
      NIC="${2:-}"
      NON_INTERACTIVE="true"
      shift 2
      ;;
    --peer|--peers)
      PEERS_RAW="${2:-}"
      NON_INTERACTIVE="true"
      shift 2
      ;;
    --unicast)
      UNICAST_MODE="true"
      ALLOW_MULTICAST="false"
      shift
      ;;
    --no-multicast)
      ALLOW_MULTICAST="false"
      shift
      ;;
    --out)
      TARGET_FILE="${2:-}"
      shift 2
      ;;
    --no-daemon-restart)
      NO_DAEMON_RESTART="true"
      shift
      ;;
    --non-interactive|-y)
      NON_INTERACTIVE="true"
      shift
      ;;
    -h|--help)
      echo "Usage: $0 [--unicast] [--nic <interface>] [--peers <ip1,ip2>] [--no-multicast] [--out <xml_path>] [--non-interactive]"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "${TARGET_FILE}" ]]; then
  if [[ "${UNICAST_MODE}" == "true" ]]; then
    TARGET_FILE="${TARGET_DIR}/cyclonedds_unicast.xml"
  else
    TARGET_FILE="${TARGET_DIR}/cyclonedds.xml"
  fi
fi

show_interfaces() {
  echo "Detected network interfaces:"
  if command -v ip >/dev/null 2>&1; then
    ip -4 -brief addr | awk '$1 != "lo" && $1 != "docker0" { printf "  - %-14s %s (%s)\n", $1, $3, $2 }'
  else
    echo "  (ip command not found)"
  fi
}

if [[ "${NON_INTERACTIVE}" != "true" && -t 0 ]]; then
  echo "=== CycloneDDS Setup ==="
  show_interfaces
  echo ""

  read -r -p "Network interface [Enter = autodetermine]: " INPUT_NIC
  NIC="${INPUT_NIC// /}"

  read -r -p "Peer IP(s), comma-separated [Enter = none / multicast only]: " INPUT_PEERS
  PEERS_RAW="${INPUT_PEERS// /}"

  read -r -p "AllowMulticast? [Y/n]: " INPUT_MC
  case "${INPUT_MC,,}" in
    n|no|false|0) ALLOW_MULTICAST="false" ;;
    *) ALLOW_MULTICAST="true" ;;
  esac

  echo ""
fi

mkdir -p "$(dirname "${TARGET_FILE}")"

if [[ -f "${TARGET_FILE}" ]]; then
  BACKUP="${TARGET_FILE}.bak.$(date +%Y%m%d_%H%M%S)"
  cp "${TARGET_FILE}" "${BACKUP}"
  echo "Backed up existing file -> ${BACKUP}"
fi

if [[ -n "${NIC}" ]]; then
  IFACE_XML="<NetworkInterface name=\"${NIC}\" priority=\"default\" multicast=\"${ALLOW_MULTICAST}\"/>"
else
  IFACE_XML="<NetworkInterface autodetermine=\"true\" priority=\"default\" multicast=\"${ALLOW_MULTICAST}\"/>"
fi

DISCOVERY_XML=""
if [[ -n "${PEERS_RAW}" || "${UNICAST_MODE}" == "true" ]]; then
  PEER_LINES=""
  HAS_LOOPBACK="false"
  if [[ -n "${PEERS_RAW}" ]]; then
    IFS=',' read -ra PEER_ARR <<< "${PEERS_RAW}"
    for ip_addr in "${PEER_ARR[@]}"; do
      ip_addr="${ip_addr// /}"
      [[ -z "${ip_addr}" ]] && continue
      [[ "${ip_addr}" == "127.0.0.1" ]] && HAS_LOOPBACK="true"
      PEER_LINES="${PEER_LINES}        <Peer address=\"${ip_addr}\"/>"$'\n'
    done
  fi
  if [[ "${UNICAST_MODE}" == "true" && "${HAS_LOOPBACK}" != "true" ]]; then
    PEER_LINES="        <Peer address=\"127.0.0.1\"/>"$'\n'"${PEER_LINES}"
  fi
  if [[ -n "${PEER_LINES}" ]]; then
    if [[ "${UNICAST_MODE}" == "true" ]]; then
      DISCOVERY_XML="    <Discovery>
      <ParticipantIndex>auto</ParticipantIndex>
      <MaxAutoParticipantIndex>32</MaxAutoParticipantIndex>
      <Peers>
${PEER_LINES}      </Peers>
    </Discovery>"
    else
      DISCOVERY_XML="    <Discovery>
      <Peers>
${PEER_LINES}      </Peers>
    </Discovery>"
    fi
  fi
fi

cat > "${TARGET_FILE}" <<EOF
<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config"
            xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
            xsi:schemaLocation="https://cdds.io/config https://raw.githubusercontent.com/eclipse-cyclonedds/cyclonedds/master/etc/cyclonedds.xsd">
  <Domain id="any">
    <General>
      <!-- Avoid Linux kernel IP fragmentation (MTU 1500) that causes IpReasmFails on large images. -->
      <MaxMessageSize>65500B</MaxMessageSize>
      <FragmentSize>1400B</FragmentSize>
      <Interfaces>
        ${IFACE_XML}
      </Interfaces>
      <AllowMulticast>${ALLOW_MULTICAST}</AllowMulticast>
    </General>
    <Internal>
      <SocketReceiveBufferSize min="64MB"/>
      <SocketSendBufferSize min="64MB"/>
    </Internal>
${DISCOVERY_XML}
  </Domain>
</CycloneDDS>
EOF

python3 -c "import xml.etree.ElementTree as ET; ET.parse('${TARGET_FILE}'); print('XML OK: ${TARGET_FILE}')"

if [[ "${NON_INTERACTIVE}" != "true" && -t 0 ]]; then
  read -r -p "Add ROS_DOMAIN_ID / RMW_IMPLEMENTATION / CYCLONEDDS_URI to ~/.bashrc? [y/N]: " ADD_RC
  if [[ "${ADD_RC,,}" =~ ^(y|yes)$ ]]; then
    read -r -p "ROS_DOMAIN_ID [Enter = 4]: " INPUT_DOMAIN
    DOMAIN_ID="${INPUT_DOMAIN:-4}"
    cat >> "${HOME}/.bashrc" <<EOF

# CycloneDDS setup (added by setup_cyclonedds.sh)
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://\$HOME/.config/cyclonedds/cyclonedds.xml"
export ROS_DOMAIN_ID=${DOMAIN_ID}
EOF
    echo "Updated ~/.bashrc (ROS_DOMAIN_ID=${DOMAIN_ID}). Open a new terminal or run: source ~/.bashrc"
  fi
fi

if [[ "${NO_DAEMON_RESTART}" != "true" ]] && command -v ros2 >/dev/null 2>&1; then
  ros2 daemon stop >/dev/null 2>&1 || true
  ros2 daemon start >/dev/null 2>&1 || true
  echo "Restarted ros2 daemon."
fi

echo "Done."
