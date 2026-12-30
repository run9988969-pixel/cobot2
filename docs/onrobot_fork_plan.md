# OnRobot RG2 드라이버 Fork 설계안 (`onrobot-ros2`)

실기 테스트 검증 후 GitHub에 fork를 공개하고 팀과 공유하기 위한 최소 수정 설계 문서입니다.

- **대상 원본**: `ABC-iRobotics/onrobot-ros2` (현재 사용 커밋: `c6e3903`)
- **상태**: **로컬 패치·빌드·오프라인 검증 완료** (`~/cobot2_ws/src/onrobot-ros2` 브랜치 `feat/rg2-status-and-action`, 실기 테스트 후 GitHub push·공유 예정)
- **참고**: 로봇 팔 `doosan-robot2`도 이미 동일한 방식으로 `ROKEY-SPARK/doosan-robot2_jazzy` fork를 고정해 사용 중입니다.

---

## 1. 왜 Fork가 필요한가

현재 `onrobot-ros2`의 밑단 통신 코드(`comModbusTcp.py`)는 이미 필요한 하드웨어 데이터를 모두 읽고 쓸 수 있습니다.

- **쓰기**: `sendCommand(force, joint_angle, command_type)` — 절대 힘(`force`) + 목표 폭 + 제어 비트 전송
- **읽기**: `getStatus()` — `width`, `relative_width`, `busy`, `grip`(물체 잡힘 비트), `safety`, `s1_p/t`, `s2_p/t`

하지만 상위 노드인 `OnRobotRGControllerServer.py`가 이 정보를 그대로 노출하지 않아 아래 문제가 발생합니다.

| 현재 한계 | 영향 |
| --- | --- |
| `busy`, `grip`, `gwdf`, `safety`를 ROS 토픽으로 발행하지 않음 | 상위 코드가 `/onrobot_joint_states` 변화량으로 완료/`is_holding()`을 **추측**해야 함 |
| `/onrobot/sendCommand`가 문자열 1개(`'o'`, `'c'`, `'i'`, `'d'`, 정수 폭)만 받음 | 물체별로 다른 파지력을 숫자로 한 번에 지정하기 어려움 |
| 시작 기본 힘이 `self.max_force`(`40 N`)로 고정됨 | 약한 물체·보조 작업 초기에 과도한 힘이 걸릴 수 있음 |
| `GripperCommand` 액션 이름이 `/rg6_controller`로 고정되고 `goal.max_effort`를 무시함(`self.max_force / 20` 고정) | RG2에서도 이름이 어긋나고 액션으로 힘을 바꿀 수 없음 |

상위 앱 코드에서 Modbus 소켓을 직접 여는 대신, **드라이버에서 한 번만 손실 없이 노출**하면 팀원 모두가 같은 추상화 경계 위에서 안전하고 단순하게 개발할 수 있습니다.

---

## 2. 협업 경계 규칙

> 그리퍼 제어와 상태 조회는 기본적으로 `/onrobot/*` ROS 인터페이스를 통해 진행합니다.  
> 만약 이 경계를 넘어 하위 통신(Modbus 등)을 직접 다뤄야 하는 상황이 생기면, 포트 충돌이나 시뮬·실기 호환성 영향이 있을 수 있으므로 **직접 구현하기 전에 왜 필요한지 이유를 정리하고 팀원과 먼저 상의해 주세요.**

---

## 3. 최소 수정 설계 (새 `.msg` 추가 없음)

`onrobot_rg_msgs`에 이미 **`OnRobotRGInput.msg`**가 정의돼 있으므로 기존 메시지 타입을 그대로 재사용합니다. `comModbusTcp.py`는 건드리지 않고 `OnRobotRGControllerServer.py` 중심으로 최소한만 보강합니다.

### 3.1 상태 토픽 발행: `/onrobot/status` (`onrobot_rg_msgs/msg/OnRobotRGInput`, 50 Hz)

`getStatus()` 타이머 루프에서 `/joint_states`와 함께 발행합니다.

| 필드 | 타입 / 단위 | 의미 |
| --- | --- | --- |
| `gfof` | `uint16` (`1/10 mm`) | 현재 핑거팁 오프셋 |
| `ggwd` | `uint16` (`1/10 mm`) | 오프셋 미적용 손가락 폭 |
| `gwdf` | `uint16` (`1/10 mm`) | 오프셋 적용 실제 손가락 폭 |
| `gsta` | `uint8` (비트필드) | bit 0=`Busy`, bit 1=`Grip detected`, bit 2=`S1 pushed`, bit 3=`S1 trigged`, bit 4=`S2 pushed`, bit 5=`S2 trigged`, bit 6=`Safety error` |

- **효과**: 오케스트레이터·UI·로거·안전 모니터 등 여러 노드가 동시에 구독 가능하며, `busy`와 `grip_detected`를 추측 없이 그대로 사용합니다.
- **검증 확인 포인트**: `comModbusTcp.py`의 `getStatus()`가 반환하는 `s1_p`, `s1_t`, `s2_p`, `s2_t`, `safety`, `busy`, `grip` 비트를 `gsta` 비트 위치(bit 0~6)에 정확히 패킹해야 합니다.

### 3.2 명령 인터페이스: `control_msgs/action/GripperCommand` 정리

- **Goal**: `command.position` (관절각 rad — 또는 별도 문서화된 매핑), `command.max_effort` (N, `0` 이하이면 `default_force` 사용, `max_force` 상한 클램프)
- **Feedback / Result**: `position`, `effort`, `stalled` *(물체 잡힘/정지)*, `reached_goal` *(실제 `busy == 0` 기준 판정)*
- **Cancel**: `"멈춰/취소"` 음성·키보드 입력 시 즉시 정지 명령(`rctr = 8`) 전송 후 `canceled` 반환
- **액션 이름**: 파라미터화(예: `/onrobot/action_name`, 기본값 또는 RG2 기준 이름 정리 — 기존 `/rg6_controller` 하위 호환 여부는 팀과 확인)
- **기존 `/onrobot/sendCommand` (`SetCommand`)**: 단순 테스트·기존 코드 호환을 위해 그대로 유지

### 3.3 안전한 시작 기본 힘 파라미터: `/onrobot/default_force`

- 기존: `self.command.rgfr = self.max_force` (`400` = `40.0 N` 고정)
- 변경: `/onrobot/default_force` ROS 파라미터 추가 (RG2 권장 기본값 예: `150` = `15.0 N`, 범위 `0..max_force` 클램프)
- *참고*: `self.max_force`는 하드웨어 상한 클램프 용도로만 유지하며, `grip_detected` 판정과는 무관합니다(`grip_detected`는 그리퍼 컨트롤러 하드웨어가 직접 판정).

### 3.4 `virtual` 모드 호환 (`gripper_virtual_node.py` 참고)

- `m0609_rg2_integration`의 `gripper_virtual_node.py`는 현재 `/onrobot/sendCommand`만 제공합니다.
- 실기 검증 후 필요하면 `virtual` 노드에도 `/onrobot/status`(`OnRobotRGInput`)와 `GripperCommand` 액션을 같은 계약으로 추가해 `virtual`/`real`에서 상위 코드가 동일하게 동작하도록 맞춥니다.

### 3.5 완료 후 `rg2_gripper.py` 단순화

fork 적용 후 현재 [`../rg2_gripper.py`](../rg2_gripper.py)의 추측 로직(`wait_until_settled()`, 폭 기반 `is_holding()`)을 제거하고, `/onrobot/status`와 `GripperCommand`만 호출하는 얇은 클라이언트로 정리합니다.

---

## 4. 구현 및 오프라인 검증 현황 (2026-12-25)

- **로컬 작업 위치**: `~/cobot2_ws/src/onrobot-ros2` (`feat/rg2-status-and-action`, 원본 `c6e3903` 보존, 미push)
- **수정 파일**: `onrobot_rg_control/onrobot_rg_control/OnRobotRGControllerServer.py` (`+118 / -55`)
  - `comModbusTcp.py`, `onrobot_rg_msgs`, `m0609_rg2_integration`은 수정하지 않음
- **함께 발견·수정한 기존 버그**
  - 기존 `execute_callback()`이 `comIsaacSim.py`에만 있는 `self.gripper.joint_angle`/`busy` 속성을 직접 참조해 **실기 Modbus 백엔드에서 `AttributeError` 크래시가 날 수 있던 문제** → `getStatus()` 딕셔너리 기준으로 통일
  - `goal.max_effort`를 무시하고 `self.max_force / 20`(`20 N`)으로 고정 전송하던 문제 → `resolve_action_force_n()`로 반영
  - `feedback.reached_goal` 초기화 누락 및 기동 직후 조기 완료 위험 → `0.5 s` 유예·`10 s` 타임아웃·`cancel`(`rctr=8`) 처리 추가
- **빌드 & 오프라인 검증**
  - `colcon build --symlink-install --packages-select onrobot_rg_control` 성공
  - 가짜(mock) 백엔드 기반 테스트 통과: 비트 패킹/음수 `gfof`, `default_force`=`150`(`15.0 N`), `open 25 N`, 물체 파지 `10 N` + `grip_detected` 비트, `max_effort=0` 폴백, 이동 중 `cancel`(`rctr=8`, `CANCELED`), 기존 `/onrobot/sendCommand` `'o'`
- **테스트 도구**: [`../test_rg2_fork.py`](../test_rg2_fork.py)
  - `python3 test_rg2_fork.py --mock` *(실기 없이 GUI + 가짜 드라이버 점검)*
  - `python3 test_rg2_fork.py --self-test` *(헤드리스 자동 mock 검증)*
  - `python3 test_rg2_fork.py --status` *(SSH용 실시간 상태 출력, 움직이지 않음)*
  - `python3 test_rg2_fork.py` *(실기 브링업 연결 GUI)*

---

## 5. 실기 테스트 계획 (GitHub 공유 전 검증)

1. **빌드 & 기동 확인**
   - `colcon build --packages-select onrobot_rg_msgs onrobot_rg_control`
   - `mode:=real` 기동 후 `ros2 topic echo /onrobot/status --once` 확인
   - `ros2 action list` / `ros2 service list`에 새 인터페이스 노출 확인
2. **빈 손 동작 테스트 (물체 없음)**
   - 열기/닫기 실행 시 `/onrobot/status`의 `gsta` bit 0(`Busy`)이 `0 → 1 → 0`으로 변하는지 확인
   - `gwdf` 값이 실측 폭과 맞는지 확인
   - 닫기 완료 후 `grip_detected`(bit 1)가 `0`인지 확인
3. **물체 파지 & 힘 비교 테스트**
   - 낮은 힘(예: `10 N`) vs 높은 힘(예: `25 N`)으로 `GripperCommand` 호출 시 실제 파지 힘 변화 확인
   - 파지 완료 후 `grip_detected`(bit 1)가 `1`이고 `gwdf`가 물체 폭과 일치하는지 확인
   - 얇은 물체(예: 3 mm 이하)에서도 하드웨어 `grip_detected`가 정상 반응하는지 확인
4. **중간 취소 & 안전 스위치 테스트**
   - 이동 중 `cancel_goal()` 호출 시 즉시 정지(`rctr = 8`) 및 `canceled` 반환 확인
   - 시작 기본 힘이 `default_force`로 안전하게 설정되는지 확인
   - S1/S2 안전 스위치 입력 시 `gsta` 비트 반영 확인
5. **회귀 확인**
   - 기존 `/onrobot/sendCommand` `'o'` / `'c'` 호출이 그대로 동작하는지 확인

---

## 6. 테스트 통과 후 GitHub 공유 & 팀 적용 절차

1. `ABC-iRobotics/onrobot-ros2`를 팀/프로젝트 관리 계정으로 fork
2. 검증된 수정 커밋을 fork의 작업 브랜치(예: `main` 또는 `cobot2-rg2`)에 push
3. 팀원 각자의 워크스페이스에서 1회 적용:
   ```bash
   cd ~/cobot2_ws/src/onrobot-ros2
   git remote set-url origin <fork-repo-url>
   git fetch origin
   git checkout <branch-or-commit>
   cd ~/cobot2_ws
   colcon build --packages-select onrobot_rg_msgs onrobot_rg_control
   source install/setup.bash
   ```
4. 이후 `cobot2`의 `rg2_gripper.py`와 `system_architecture.md`를 확정된 인터페이스 이름/커밋 기준으로 갱신
