# 팀 공용 CycloneDDS 설정 (`cyclonedds.xml` / `cyclonedds_unicast.xml`)

> **필수 확인 (실기 로봇·그리퍼 단절 방지)**
> - **단일 PC 실행(실기·Gazebo·Mock)**: CycloneDDS XML 대신 반드시 `source scripts/ros_env.sh local`을 사용하세요 (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `CYCLONEDDS_URI` 해제).
> - **멀티 PC 실행(M0609/RG2와 동일 스위치·공유기 사용)**: `AllowMulticast=true`가 켜지면 카메라·RT 멀티캐스트 패킷이 로봇(`192.168.1.100`)·그리퍼(`192.168.1.1`) 포트로 플러딩되어 하트비트 알람(`3014`)과 Modbus(`502`) 타임아웃이 발생합니다. **반드시 [`cyclonedds_unicast.xml`](cyclonedds_unicast.xml)을 `~/.config/cyclonedds/`로 복사해 PC IP만 `<Peers>`에 입력한 뒤 `source scripts/ros_env.sh unicast`로 실행하세요.**
>   ```bash
>   mkdir -p ~/.config/cyclonedds
>   cp config/cyclonedds/cyclonedds_unicast.xml ~/.config/cyclonedds/cyclonedds_unicast.xml
>   # 편집기로 ~/.config/cyclonedds/cyclonedds_unicast.xml 의 <Peer address="..."/> 에 실제 PC IP 입력
>   source scripts/ros_env.sh unicast
>   ```

대용량 이미지·Depth·`PointCloud2` 전송 시 Linux 커널 IP 단편화 재조립 실패(`IpReasmFails`)로 인해 `BEST_EFFORT` 프레임이 통째로 폐기되는 문제를 막기 위한 공용 설정입니다.

## 적용 명령 (워크스페이스 경로 무관)

### 방법 1: 대화형 스크립트 실행 (`setup_cyclonedds.sh`)
실행하면 현재 네트워크 인터페이스 목록을 보여주고, NIC / Peer IP(쉼표 구분) / Multicast / `~/.bashrc` 추가 여부를 대화형으로 입력받습니다. 기존 파일이 있으면 `.bak.<날짜>`로 자동 백업하고, XML 검증과 `ros2 daemon` 재시작까지 한 번에 수행합니다.

```bash
# 대화형 실행 (권장)
./setup_cyclonedds.sh

# 비대화형 옵션 실행도 지원
./setup_cyclonedds.sh --nic <NIC_NAME> --peers <PEER_IP_1>,<PEER_IP_2>
```

### 방법 2: 레포 없이 바로 복사·붙여넣기
```bash
mkdir -p ~/.config/cyclonedds && cat > ~/.config/cyclonedds/cyclonedds.xml <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<CycloneDDS xmlns="https://cdds.io/config"
            xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance"
            xsi:schemaLocation="https://cdds.io/config https://raw.githubusercontent.com/eclipse-cyclonedds/cyclonedds/master/etc/cyclonedds.xsd">
  <Domain id="any">
    <General>
      <MaxMessageSize>65500B</MaxMessageSize>
      <FragmentSize>1400B</FragmentSize>
      <Interfaces>
        <NetworkInterface autodetermine="true" priority="default" multicast="true"/>
      </Interfaces>
      <AllowMulticast>true</AllowMulticast>
    </General>
    <Internal>
      <SocketReceiveBufferSize min="64MB"/>
      <SocketSendBufferSize min="64MB"/>
    </Internal>
  </Domain>
</CycloneDDS>
EOF
ros2 daemon stop && ros2 daemon start
```

`~/.bashrc`에 아래 3줄을 추가한 뒤 **새 터미널**을 열고 `ros2 daemon stop && ros2 daemon start`를 실행하세요.

```bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export CYCLONEDDS_URI="file://$HOME/.config/cyclonedds/cyclonedds.xml"
export ROS_DOMAIN_ID=4
```

## 핵심 설정 이유

| 항목 | 값 | 이유 |
|---|---|---|
| `FragmentSize` | `1400B` | 표준 MTU(`1500B`) 이하로 잘라 **커널 IP 단편화를 0건으로 방지** (`IpReasmFails` 차단) |
| `MaxMessageSize` | `65500B` | 단편화 단위를 CycloneDDS 유저 공간(64 MB 버퍼)에서 재조립 |
| `SocketReceiveBufferSize` / `Send` | `min="64MB"` | 대용량 RGB/Depth 버스트 시 UDP 소켓 드롭 방지 |
| `autodetermine` | `true` | 팀원 PC별 NIC 이름(`<NIC_1>`, `<NIC_2>` 등) 차이 없이 공용 사용 |

> **다중 인터페이스 / 라우터 경유 시**
> - 유선·Wi-Fi가 동시에 켜져 있으면 `<NetworkInterface name="<NIC_NAME>" .../>`처럼 유선 NIC 이름을 명시하는 편이 안전합니다.
> - 라우터 너머로 멀티캐스트가 막힐 때만 `<Discovery><Peers><Peer address="..."/></Peers></Discovery>` 주석을 해제하세요.

## 정상 반영 확인

```bash
# XML 문법 확인
python3 -c "import xml.etree.ElementTree as ET, os; ET.parse(os.path.expanduser('~/.config/cyclonedds/cyclonedds.xml')); print('XML OK')"

# 이미지 수신 중 IpReasmFails 증가가 멈추는지 확인
nstat -az IpReasmFails IpReasmTimeout UdpRcvbufErrors
```
