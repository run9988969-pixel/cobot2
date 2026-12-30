# [비공식 확장 로드맵] 멀티모달(언어·시선) 상태 매핑, 물체 어포던스·대체 도구 추론 및 알고리즘 → IL/RL 확장 설계

> **문서 성격 (비공식 연구·프로토타입 초안)**: 본 문서는 현재 실기 검증 범위 밖의 중장기 아이디어·논문 조사·프로토타입 구상(`S1~S5`, `Proto-A/B/C`)을 모아 둔 비공식 로드맵입니다. 팀 확정 마일스톤이 아니며, 실기 기본 검증 완료 이후 선택적으로 착수합니다.

본 문서는 두산 **M0609** 로봇팔 · **OnRobot RG2** 그리퍼 · 손목 **RealSense D435i** · 외장 웹캠 기반 시선 추적(`eye_tracking`) 및 작업 공간 TSDF 맵(`robot_scan`) 구성에서,
1. **언어(발화) + 시선(Gaze) + 로봇·환경 상태**를 어떻게 모호성 없이 태스크와 파라미터로 매핑할 것인가,
2. **타겟 물체의 종류·부위별 어포던스(Part Affordance)·물리 상태**에 따라 파지·이동·접촉 디테일을 어떻게 분기할 것인가,
3. 현재 구축된 **알고리즘 제어기(`ArmStep` + `GripStep` + `StopFlags`)를 폐기하지 않고 딥러닝(VLM / 모방학습) → 강화학습(Residual RL / HIL-SERL)으로 어떻게 순차 전환·결합**할 것인가를 관련 논문·실무 사례와 함께 정리한 기술 로드맵입니다.

---

## 1. 전체 계층 아키텍처: 안전 불변식(Safety Simplex) 위의 점진적 슬롯 교체

핵심 원칙은 **"상위 추론과 궤적 생성기는 알고리즘 → VLM → IL → Residual RL로 진화하더라도, 최하단 안전 불변식(`StopFlags`, `workspace_bounds`, `Fail-Hold`)과 데이터 녹화 계약(`BagRecorder` Raw MCAP)은 단일 구조로 유지한다"**는 것입니다.

```mermaid
flowchart TD
    subgraph Input["1. 멀티모달 입력 계층"]
        Speech["음성 ASR (단어별 타임스탬프) · 예: 이 컵 저 받침대 위에 올려줘"]
        Gaze["시선 추적 모듈 (UniGaze-B) · 2D 화면 좌표 / 3D 시선 광선 (1.3도~1.9cm)"]
        Scene["환경 관측 (D435i RGB-D + TSDF 정적 맵) · 3D 객체 인스턴스 · 부위 키포인트"]
        Tel["로봇 상태 (ArmTelemetry 15~100Hz) · holding_object · active_phase · F/T · RG2 폭"]
    end

    subgraph Grounding["2. 시공간 상태 매핑 & 어포던스 추론 계층"]
        Sync["시선-발화 시간 정렬 링버퍼 (t_word - 1.2s ~ +0.3s) + Midas Touch 게이트"]
        Fusion["베이지안 대상 추론 & 상태 조건부 의도 해석 · Stage 1 확률/규칙 -> Stage 2 VLM"]
        Afford["물체 x 태스크 어포던스 컴파일러 · 부위 선택(몸통 vs 손잡이) · 6-DoF 접근축 · 순응 강성"]
    end

    subgraph Execution["3. 실행 계층 (ArmStep + GripStep 슬롯 교체)"]
        GenA["Stage 1 Generator · 직선 보간(amovel) + MoveIt 2 + 2스텝 재관측"]
        GenB["Stage 2 Generator · ReKep 키포인트 제약 실시간 최적화 / PBVS 서보"]
        GenC["Stage 3 Generator · 모방학습 정책 (ACT / Diffusion Policy / VLA)"]
        GenD["Stage 4 Decorator · Residual RL + HIL-SERL (a = a_base + Δa_RL)"]
    end

    subgraph Safety["4. 불변 안전 래퍼 & 데이터 루프"]
        Guard["하드 안전 게이트 (StopFlags · TaskComplianceCtrl · Fail-Hold) · 외력 상한 · 작업 반경"]
        MCAP["Raw MCAP 에피소드 로거 (BagRecorder) · 원문 발화 + 시선 + 손목 영상 + 100Hz 외력 + 개입"]
    end

    Speech --> Sync
    Gaze --> Sync
    Scene --> Fusion
    Tel --> Fusion
    Sync --> Fusion
    Fusion --> Afford
    Afford --> GenA
    Afford --> GenB
    Afford --> GenC
    GenA --> GenD
    GenC --> GenD
    GenD --> Guard
    Guard --> MCAP
    MCAP -.->|"오프라인 변환 (LeRobot / RL Buffer)"| GenC
    MCAP -.->|"오프라인/온라인 보상·개입 학습"| GenD
```

---

## 2. 언어(Language) + 시선(Gaze) + 로봇 상태(State) 멀티모달 매핑 설계

### 2.1 선행 연구에서 검증된 3대 핵심 난제와 해법

| 난제 | 현상 및 실패 원인 | 대표 논문 · 실무 해법 | `cobot2` 적용 방식 |
| --- | --- | --- | --- |
| **1. Midas Touch 문제** | 사람이 주변을 둘러보는 일상 시선(스캐닝)을 로봇이 선택 명령으로 오인해 오작동 | *Jacob (1990)*; **HARMONIC** *(Admoni & Srinivasa, HRI 2017)*; **GAMMA** *(2024)* — **발화·체류 게이팅(Cross-Modal Gating)** | 시선은 **공간 지시자(Spatial Resolver)** 역할만 수행하고, 실행 트리거는 반드시 **발화 의도(또는 명시적 확인)**가 열도록 분리 |
| **2. 선행 시선-발화 시간차 (Anticipatory Gaze)** | 사람은 `"이거"`라고 말하기 **`0.8~1.8초 전`**에 대상을 먼저 보고, 문장 끝(`"놔 줘"`)에는 이미 목적지로 시선을 옮김. ASR 완료 시점의 `최신 시선`을 읽으면 엉뚱한 물체가 선택됨 | *Griffin & Bock (2000)*; **EDITH** *(2024)* — **단어 타임스탬프 역추적 윈도우** + 고정(Fixation)/도약(Saccade) 분리 | 최근 5초 시선 고정(Fixation) 링버퍼를 유지하고, Whisper 단어별 타임스탬프 `[t_start - 1.2s, t_end + 0.3s]` 구간에서 지시어마다 별도 시선 클러스터를 바인딩 |
| **3. 시선 각도 불확실성 & 밀집 물체 모호성** | 외장 웹캠 시선 추정(`UniGaze-B`: 평균 `1.3°~1.7°`, 약 `1.6~1.9 cm`)은 약통 2개가 붙어 있을 때 단일 점으로 확정하기 위험함 | **GIRAF** *(Cui & Sadigh, Stanford 2023–2024)*; 베이지안 공유 자율성(Shared Autonomy) — **시선 원뿔(Gaze Cone) 확률 분포 + 엔트로피 기반 능동 질의** | 단일 픽셀이 아닌 3D 가우시안 원뿔($\sigma_\theta \approx 1.7^\circ$)과 언어 의미·현재 로봇 상태를 곱해 사후확률 $P(o_i)$를 계산하고, 1·2위 확률 차($\Delta P$)가 낮을 때만 확인 질문 수행 |

### 2.2 시선 좌표의 2단계 공간 접지 (2D 모니터 모드 → 3D 실공간 Ray-TSDF 모드)

저장소 내 시선 추적(`eye_tracking`) 및 3D 스캔(`robot_scan`) 모듈과 아래 두 단계로 직결됩니다.

1. **Mode A — 화면 시선 접지 (1단계 즉시 연동)**
   - 사용자가 전체 화면 모니터에 띄운 카메라 뷰를 보며 발화 → `UniGaze-B` 화면 좌표 `(u_scr, v_scr)`를 손목 카메라 원본 해상도(`1280×720`)로 역변환 → `/cobot2/estimate_grasp` 호출.
2. **Mode B — 실공간 3D 시선 광선 × 정적 TSDF 맵 교차 (2단계 비모니터 자연 상호작용)**
   - 사용자가 모니터가 아닌 **실제 식탁/작업대 위 물체**를 직접 바라봄.
   - 외장 웹캠(`T_base_webcam` 외부 보정 완료)에서 나온 3D 시선 광선 $\mathbf{r}(t) = \mathbf{o}_{\text{eye}} + t\,\mathbf{d}_{\text{gaze}}$를 `robot_scan`으로 구축한 **Open3D TSDF 작업대 메쉬(`mesh.ply`) 및 실시간 3D 검출 객체 바운딩 볼륨**과 교차(Ray-casting)시킵니다.
   - **능동 시점 이동 (`INSPECT_AT` 스킬)**: 손목에 달린 D435i가 현재 그 방향을 보고 있지 않더라도, 3D 시선 교차점 $\mathbf{p}_{\text{gaze}}$ 상공으로 손목 카메라를 먼저 회전·이동시켜 정밀 RGB-D 관측(`RefineGrasp`)을 수행합니다.

### 2.3 시공간 멀티모달 결합 수식 및 다중 지시어 슬롯 바인딩

발화 내 지시 구문 $k \in \{\text{target}, \text{destination}\}$(예: `"이 컵"[k=1]` + `"저 받침대 위에"[k=2]`) 각각에 대해 시간 창 $W_k = [t_{k,\text{start}} - 1.2\text{s},\; t_{k,\text{end}} + 0.3\text{s}]$ 안의 고정(Fixation, 각속도 $< 30^\circ/\text{s}$, 지속 $\ge 180\text{ ms}$) 평균 광선 $\bar{\mathbf{d}}_k$를 추출한 뒤, 장면 내 후보 객체 $o_i$의 사후 확률을 계산합니다:

$$P(o_i \mid \bar{\mathbf{d}}_k, L_k, S) \propto \underbrace{\exp\!\left(-\frac{\theta(o_i, \bar{\mathbf{d}}_k)^2}{2\sigma_{\text{gaze}}^2}\right)}_{\text{3D 시선 원뿔 우도}} \times \underbrace{P_{\text{sem}}(o_i \mid L_k)}_{\text{클래스·색상·속성 일치도}} \times \underbrace{P_{\text{afford}}(o_i \mid \text{Action}, S)}_{\text{현재 로봇 상태·태스크 가능성}}$$

- **확정 실행 조건**: $P(o^*) \ge 0.75$ 이고 $P(o_{(1)}) - P(o_{(2)}) \ge 0.30$ → 즉시 타깃 확정.
- **모호성 해소(Disambiguation) 조건**: $P(o_{(1)}) - P(o_{(2)}) < 0.30$ 또는 고위험 동작(`POUR_TILT`, 뜨거운 음료) → 상위 2개 후보를 화면 강조(또는 손목 카메라 지향) 후 `"왼쪽 주황 약통과 오른쪽 흰 약통 중 어느 것인가요?"`로 1회 질의.

### 2.4 로봇 상태(`holding_object`, `active_phase`) 조건부 발화·시선 전이표

동일한 발화와 시선이라도 **현재 로봇의 물리 상태 $S = (\text{holding\_object}, \text{active\_phase})$**에 따라 매핑되는 액션이 완전히 달라져야 자연스러운 보조 상호작용이 됩니다.

| 사용자 발화 예시 | 동반 시선 ($F_1, F_2$) | 로봇 현재 상태 ($S$) | 매핑되는 시스템 동작 (`TaskGoalSpec` / 제어 개입) |
| --- | --- | --- | --- |
| `"저거 가져다 줘"` | $F_1$: 컵/약통 | `IDLE`, `holding=False` | `HANDOVER(target=F_1)` (시야 밖이면 `INSPECT_AT(F_1)` 선행 후 파지) |
| `"이거 저기 올려놔"` | $F_1$: 물체, $F_2$: 받침대/위치 | `IDLE`, `holding=False` | $F_2$가 객체 위면 `PLACE_ON_OBJECT(target=F_1, secondary=F_2)`, 빈 바닥이면 `PLACE_AT(target=F_1, dest=F_2)` |
| `"여기 놔 줘"` | $F_1$: 테이블 특정 지점 | **`holding=True` (파지 중 또는 Fail-Hold 대기)** | 새로 집지 않고 **현재 들고 있는 물체**를 `PLACE_AT(dest=F_1)`(안전 배치 복구 확장)로 즉시 연결 |
| `"됐어, 놔"` / `"받았어"` | (시선 무관) | `DELIVER` (`HANDOVER` 대기 중) | `/cobot2/confirm_handover` (`ExternalSignal`) 트리거 → 그리퍼 개방 후 후퇴 |
| `"조금 더 왼쪽으로"` / `"천천히"` | (선택적 방향 시선) | `TRANSPORT` / `DELIVER` 이동 중 | **온라인 언어 교정(GIRAF 패턴)**: 런타임 `travel_speed_m_s` 감속 또는 목표 좌표 $\Delta \mathbf{p}$ 오프셋 실시간 보정 |
| `"잠깐 멈춰"` | (시선 무관) | 모든 이동 단계 | 즉시 `Cancel` + **`Fail-Hold` 파지 유지 정지** (물체 절대 낙하 금지) |

---

## 3. 태스크 카탈로그 확장 및 물체 어포던스(Part Affordance) 기반 동작 세분화

### 3.1 왜 '물체 라벨 1개 = 고정 파지 1개'로는 부족한가? (Task-Oriented Grasping)

*TaskGrasp (Murali et al., CoRL 2020)*, *GraspGPT (Tang et al., IEEE RA-L 2023)*, *AffordGrasp (2024)*, *FoundationGrasp (IEEE TASE 2025)*가 공통으로 입증한 핵심 사실은 **"같은 물체라도 수행할 태스크에 따라 잡아야 할 부위(Grasp Part)와 피해야 할 부위(Avoid Part), 접근 각도(6-DoF), 이동 자세 제약이 달라진다"**는 점입니다.

- **예시 (머그컵 `mug`)**:
  - `TIDY`(정리함에 넣기): 상단 비스듬한 림/몸통 파지 허용.
  - `HANDOVER`(사용자에게 건네기): 로봇이 손잡이를 잡아버리면 사용자가 잡을 곳이 없음 → **원통 몸통(`body`)을 측면 파지(`tilt=75~85°`)하고, 전달 위치에서 손잡이(`handle`)가 사용자 쪽(`+X_user`)을 향하도록 손목 Yaw를 회전**해야 함.
  - `POUR_TILT`(물 따르기): 내용물 유무(`liquid_filled=True`)에 따라 이동 중 `keep_level=True`(가속도 제한 포함)를 유지하고, 회전 중심을 그리퍼 중심이 아닌 **컵 주둥이 키포인트($\mathbf{k}_{\text{spout}}$)**에 두고 기울여야 쏟아지지 않음(*ReKep* 관계형 키포인트 제약).

### 3.2 물체 부류 × 물리 상태 × 태스크별 세부 동작 매핑 매트릭스

| 물체 부류 / 예시 | 핵심 물리 속성 | 태스크별 부위·6-DoF 파지 디테일 (`GraspSpec`) | 이동 · 접촉 · 순응 제어 디테일 (`Motion & Contact`) |
| --- | --- | --- | --- |
| **개방형 액체 용기**<br/>(`cup`, `mug`, `tumbler`) | `liquid_filled`, `open_top`, `handle_axis` | • `HANDOVER`: 몸통 측면(`tilt=75°~85°`, `Zg=0.5H`), 손잡이 회피 → 전달 시 손잡이 사용자 지향 회전<br/>• `POUR_TILT`: 미끄럼 방지 파지력(`18~22 N`) | • 이동 전 구간 `keep_level=True` (Roll/Pitch 오차 `< 3°`), 속도 `≤ 25 mm/s`<br/>• 내려놓기: `TaskComplianceCtrl`(`Kz=300 N/m`) + `ForceExceed("-z", 6 N)` 소프트 터치 |
| **밀폐 원통·약병**<br/>(`medicine_bottle`, `water_bottle`) | `cylindrical`, `tip_over_risk` (`H/W > 2.2`) | • 세장비 `H/W ≤ 2.0`: 상부/사선(`tilt=0°~35°`)<br/>• 세장비 `H/W > 2.0`: 넘어짐 방지를 위해 무게중심 높이(`Zg=0.55H`) 측면 파지(`tilt=80°`) | • 2스텝 `Pre-grasp` 재관측으로 원근 깊이 편차 보정 후 최소 개방(`W_obj + 22 mm`) 진입 |
| **초박형 평면 물체**<br/>(`card`, `smartphone`, `tablet`) | `thin_flat` (`H < 12 mm`), `hard_table_contact` | • 바닥 위 직접 수직 집기 금지(손가락-테이블 충돌)<br/>• **선행 조작(`SLIDE_TO_EDGE_PICK`)**: 실리콘 패드 마찰로 트레이 경사/테이블 가장자리까지 슬라이드 후 측면 핀치 | • 슬라이드 구간: 수직 순응(`Kz=150 N/m`, 목표 수직 하중 `4~5 N` 유지)으로 물체 이탈 방지 |
| **기능성 도구·기기**<br/>(`spoon`, `remote`, `eyeglasses`) | `functional_head` vs `grip_handle`, `fragile` | • 사용자가 바로 쥘 수 있도록 **기능부 목(neck) 또는 측면 중앙**을 파지하고 손잡이(`grip_handle`)를 비워 둠(`READABLE_PRESENT`는 화면/버튼이 사용자 시선을 향하도록 정렬) | • 안경 등 `fragile=True`: `grip_force_n = 8~10 N` 상한 클램프, 접촉 충격 제한 |
| **비정형·연질 물체**<br/>(`snack_pouch`, `towel`, `cloth`) | `deformable`, `variable_width` | • 주름 마루(Ridge) 또는 중앙 볼록부 최고점 수직 파지(`Zg` 약간 깊게, `expect_object=True` + 폭 하한 완화) | • 닫힌 뒤 들어 올릴 때 `gwdf`(실측 그리퍼 폭) 급감 감시 → 미끄러짐 감지 시 재파지 |
| **환경 스위치·관절 구조**<br/>(`call_button`, `rocker_switch`, `drawer`) | `spring_return` / `1dof_prismatic` / `1dof_revolute` | • 버튼/스위치: `GripStep(width=0, expect_object=False)`<br/>• 서랍 손잡이(`PULL_ARTICULATED`): 손잡이 고리 파지 후 구속 궤적 추종 | • `PRESS`: `ForceExceed("z", 6~8 N)` 후 **0.18s 정지 안정화 → 저속 후퇴**<br/>• `PULL_ARTICULATED`: 횡방향 저강성(`K_perp=100 N/m`) 순응 제어로 궤적 오차에 의한 끼임(Binding) 반력 해소 |

### 3.3 단계적으로 확장할 신규 태스크 카탈로그 (Wave 2.5 ~ Wave 3)

현재 구현 완료된 7종(`HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `RETURN_LOOKOUT`, `PRESS`, `PUSH_SLIDE`) 위에 아래 6종을 `SkillRegistry`에 순차 추가합니다.

1. **`INSPECT_AT`** *(능동 시점 이동)*: 3D 시선 교차점이나 가려진 영역 상공으로 손목 D435i를 지향해 고해상도 RGB-D 및 시맨틱 부위를 재획득.
2. **`READABLE_PRESENT`** *(시각 제시·보조 독서)*: 약통 라벨·스마트폰 화면·리모컨을 사용자 눈높이 전방 `35~45 cm`에 수직 정렬해 `HoldCurrent`로 비춰 줌(음성 `"다 봤어"` 또는 `"다시 내려놔"`로 종료).
3. **`SLIDE_TO_EDGE_PICK`** *(초박형 물체 복합 파지)*: `PUSH_SLIDE`(순응 하중 유지) + 가장자리 노출 후 측면 6-DoF `GRASP` 결합.
4. **`POUR_TILT`** *(따르기)*: 주둥이 키포인트($\mathbf{k}_{\text{spout}}$)를 대상 용기 중심 상공에 고정한 원호 회전 궤적(`ReKep` 제약 또는 학습 정책).
5. **`PULL_ARTICULATED` / `CLOSE_ARTICULATED`** *(서랍·작은 문 열기/닫기)*: `TaskComplianceCtrl` 이방성(Anisotropic) 강성 + 1자유도 원호/직선 추종.
6. **`WIPE_SURFACE` / `INSERT_DOCK`** *(표면 닦기 · 충전기/꽂이 삽입)*: 법선 방향 목표 힘 제어(`SetDesiredForce`) 및 접촉 부자유도 탐색(Residual RL 대표 타깃).

---

## 4. 알고리즘 → 딥러닝(VLM / IL) → 강화학습(Residual RL) 순차 적용 아키텍처

실기 보조 로봇에서 처음부터 End-to-End RL을 돌리는 것은 위험하고 비효율적입니다. 아래 **4단계 슬롯 진화 방식**을 사용하면 매 단계가 즉시 실용적으로 동작하면서 다음 단계의 고품질 학습 데이터를 자동 생산합니다.

### Stage 1. 구조화 알고리즘 + 순응 제어 + Raw MCAP 자동 축적 (현재 ~ 단기)
- **구성**: 시선-발화 시간창 베이지안 매핑 + YAML/그래프 어포던스 레지스트리(`ObjectProfile × TaskIntent`) + 2스텝 `RefineGrasp`(URDF STL Self-Filter + 3D 14 mm 단차 분리) + 두산 `TaskComplianceCtrl` + MoveIt 2 장애물 회피.
- **데이터 축적**: 실기 테스트와 시뮬레이션 실행마다 `BagRecorder(profile="train")`가 **발화 원문 + 시선 벡터 + 손목 RGB-D + 100 Hz 상태/외력 + 50 Hz RG2 폭/파지 + 사람 취소/트랙패드 개입**을 `bag/*.mcap`에 무손실 적재합니다.

### Stage 2. VLM 시각 프롬프팅 기반 부위 어포던스 & 관계형 제약 생성 (Zero-shot 딥러닝 도입)
- **핵심 논문 패턴**:
  - **MOKA** *(Liu et al., 2024)* & **AffordGrasp** *(2024)*: VLM에 원시 `(x,y,z)` 숫자를 직접 추측하게 하지 않고(좌표 오차 큼), 세그멘테이션된 물체 위에 후보 키포인트 번호 마크(`① 손잡이`, `② 몸통 중앙`, `③ 주둥이/뚜껑`)와 그리드 타일을 오버레이한 이미지를 입력해 **부위 선택(VQA)과 `Constraints` JSON**만 출력하게 합니다.
  - **ReKep** *(Huang et al., CoRL 2024)*: `POUR_TILT`, `READABLE_PRESENT`처럼 이동 중 기하 관계가 중요한 태스크에서 VLM이 키포인트 간 비용 함수(예: $\lVert \mathbf{k}_{\text{spout}}(T) - \mathbf{k}_{\text{cup\_top}} - [0,0,0.06] \rVert^2 + w_{\text{tilt}}\theta(t)$)를 선택·합성하고, 실제 $SE(3)$ 궤적은 수치 최적화기/IK가 10~30 Hz로 풉니다.
- **장점**: 별도 로봇 궤적 학습 데이터 없이도 **미지의 일상 물체와 복합 언어 지시("약병 라벨이 내 쪽으로 보이게 세워서 줘")**로 즉시 일반화되며, 하단 `ArmStep` 안전 검증을 그대로 통과합니다.

### Stage 3. 서브스킬 모방학습 — ACT / Diffusion Policy / 경량 VLA (`SERVO_STREAM` 슬롯 교체)
- **적용 구간**: 강체 직선 이동(`TRANSPORT`)은 MoveIt 2 / `amovel`이 이미 최적입니다. 모방학습은 알고리즘만으로 한계가 뚜렷한 **비정형 연질 물체 파지(파우치·수건), 동적 사용자 손 추적 핸드오버, 복잡한 다단계 접촉 조작**의 `ArmStep.Generator` 슬롯에만 선택적으로 투입합니다.
- **학습 파이프라인 (`MCAP → LeRobot`)**:
  1. Stage 1·2 실기 성공 에피소드 + **DART 실행 시점 미세 교란(`ExecutionJitter`) 복구 궤적** + **Isaac Sim / Isaac Lab Mimic** 도메인 랜덤화 증폭 데이터를 `mcap_to_lerobot.py`로 20~30 Hz 동기화 변환합니다.
  2. 입력 관측 $o_t = (\text{손목 D435i RGB}, \text{시선 목표 임베딩/키포인트}, q_{1:6}, \text{TCP 포즈}, F_{\text{ext}}, w_{\text{RG2}})$, 출력 행동 청크 $a_{t:t+H} = (\Delta \text{TCP 6D}, w_{\text{cmd}})$ (`H = 16~32` 스텝)로 **Diffusion Policy** *(Chi et al., RSS 2023)* 또는 **ACT** *(Zhao et al., RSS 2023)* 를 학습합니다.
  3. 추론 시 `dsr_controller2`의 `servol_stream` / `speedl_stream` (`ControllerType.SERVO_STREAM`)으로 명령을 흘려보내되, 매 틱 `StopFlags.SAFETY_FORCE` 및 `workspace_bounds` 클램프가 최하단에서 감시합니다.

### Stage 4. 접촉 고난도 스킬을 위한 Residual RL & 사람 개입 온라인 RL (`Policy Decorator` + `HIL-SERL`)
- **왜 순수 RL이 아닌 Residual + HIL-RL인가?**:
  - 충전 독 삽입(`INSERT_DOCK`), 뻑뻑한 서랍 열기(`PULL_ARTICULATED`), 정밀 버튼/스위치 조작은 `1~2 mm` 오차에도 마찰·끼임 반력이 급변해 순수 모방학습(Distribution Shift)이 자주 멈춥니다.
  - 반면 처음부터 탐색하는 순수 RL은 실기 로봇에서 위험합니다.
- **핵심 논문 패턴**:
  - **Residual Policy Learning** *(Johannink et al., ICRA 2019)* & **Policy Decorator** *(Yuan et al., 2024)*: Stage 1 알고리즘 제어기 또는 Stage 3 Diffusion/ACT 정책을 기본 정책 $a_{\text{base}}(s_t)$로 **동결(Freeze)**하고, 그 위에 작고 안전한 잔차 보정기 $\pi_\theta^{\text{res}}$만 얹습니다:
    $$a_t = a_{\text{base}}(s_t) + \text{clip}\!\left(\pi_\theta^{\text{res}}(s_t, F_{\text{ext}, t}),\; -\boldsymbol{\epsilon},\; +\boldsymbol{\epsilon}\right)$$
    여기서 잔차 한계 $\boldsymbol{\epsilon}$을 위치 `±6 mm`, 회전 `±3°`, 순응 강성 스케일로 제한하고 `TaskComplianceCtrl` 안에서 구동하므로 탐색 중에도 과도한 충돌력이 발생하지 않습니다.
  - **HIL-SERL** *(Luo et al., UC Berkeley 2024–2025)*:
    1. **Isaac Lab 사전 학습**: 통합 URDF(`M0609 + RG2 + D435i`)와 접촉 마찰·위치 오차 랜덤화 환경에서 SAC/PPO로 잔차 정책 $\pi_\theta^{\text{res}}$ 초기 가중치를 학습합니다.
    2. **실기 1~2시간 온라인 미세조정**: 실기 실행 중 로봇이 걸리거나 헤맬 때 운영자가 **HMI 3D 트랙패드 / WASD 조그(또는 SpaceMouse)**로 짧게 개입해 빠져나오게 합니다. 이 개입 데이터와 100 Hz `external_tcp_force`가 오프폴리시 리플레이 버퍼에 즉시 적재되어 소수 에피소드 만에 접촉 스킬 성공률을 95%+로 수렴시킵니다.

---

## 5. 시나리오 기반 5단계 순차 적용 계획 (`S1` → `S5`)

실기 검증 직후부터 무리 없이 한 단계씩 기능을 올릴 수 있는 시나리오 로드맵입니다.

| 시나리오 단계 | 대표 사용자 시나리오 | 새로 추가·검증되는 핵심 기술 | 성공 판정 기준 (KPI) |
| --- | --- | --- | --- |
| **S1. 실기 기준선 + 화면 시선·음성 결합**<br/>*(실기 검증 직후)* | 모니터 속 약통을 보며 `"이거 가져다 줘"`, 전달 중 `"받았어"`, 멈춘 뒤 식탁을 보며 `"여기 내려놔"` | • `UniGaze-B` 화면 시선 링버퍼 + 단어 타임스탬프 정렬<br/>• `holding_object` 상태 조건부 의도 전이<br/>• `TaskComplianceCtrl` 소프트 터치 + `train` MCAP 상시 녹화 | 지시어 대상 선택 정확도 `≥ 90%`, Midas Touch 오발동 `0건`, 파지·전달·복구 무충돌 성공 |
| **S2. 부위 어포던스 & 세장비/초박형 분기**<br/>*(알고리즘 고도화)* | `"머그컵(물 든 상태) 손잡이 잡기 편하게 건네줘"`, `"테이블 위 카드 집어 줘"`, `"약병 라벨 좀 보여줘"` | • `ObjectProfile × TaskIntent` 어포던스 컴파일러(몸통 측면 파지 + 손잡이 사용자 정렬)<br/>• `SLIDE_TO_EDGE_PICK` 및 `READABLE_PRESENT` 스킬<br/>• MoveIt 2 통합 URDF 장애물 회피(`TRANSPORT`) | 머그컵 전달 시 손잡이 사용자 방향 오차 `< 20°`, 수평 유지 기울기 `< 3°` |
| **S3. 실공간 3D 시선(Ray-TSDF) + VLM 부위 추론**<br/>*(Zero-shot 딥러닝)* | 모니터 없이 식탁 구석을 직접 보며 `"저 뒤에 있는 통 이 접시 옆에 놔 줘"`, 미등록 생활용품 지시 | • 외장 웹캠 3D 시선 광선 × `robot_scan` TSDF 맵 교차 + `INSPECT_AT` 손목 카메라 능동 지향<br/>• MOKA 시각 마크 프롬프팅 VLM 부위·제약 추론 + 모호성 능동 질문 | 초기 카메라 시야 밖 물체 지시 성공률 `≥ 85%`, 미등록 물체 태스크 적합 부위 파지 |
| **S4. 비정형 조작 & 따르기 (ReKep + 모방학습)**<br/>*(궤적 딥러닝)* | `"과자 봉지 집어 줘"`, `"물병으로 이 컵에 반쯤 따라 줘"`, 움직이는 사용자 손 위치로 동적 핸드오버 | • `ReKep` 주둥이-컵 키포인트 제약 최적화 (`POUR_TILT`)<br/>• 축적된 `bag/*.mcap` + Isaac Sim 증폭 → `LeRobot` Diffusion/ACT 학습 → `SERVO_STREAM` 연동 | 연질 파우치 파지 성공률 `≥ 85%`, 따르기 시 용기 외부 누수 `0건` |
| **S5. 접촉 고난도 스킬 (Isaac Lab + HIL-SERL)**<br/>*(잔차 강화학습)* | `"작은 서랍 열어서 약 꺼내 줘"`, `"리모컨 거치대에 꽂아 줘"` | • 기본 정책 + `TaskComplianceCtrl` 위 **Policy Decorator 잔차 RL** ($\lvert\Delta p\rvert \le 6\text{ mm}$)<br/>• HMI 트랙패드/조그 개입 신호를 리플레이 버퍼로 수집하는 **HIL-SERL** 온라인 보정 | 서랍 개폐 시 걸림 외력 `< 18 N` 유지, `±5 mm` 위치 오차 하 거치대 삽입 성공률 `≥ 90%` |

---

## 6. 당장 코드에 준비해 둘 최소 인터페이스 (선행 배선 포인트)

낮에 진행할 실기 검증과 병행하여, 이후 S1~S5 확장이 재설계 없이 꽂히도록 아래 3가지만 인터페이스 수준에서 고정해 두면 됩니다.

1. **`GazeSnapshot` / `/cobot2/episode_context` 타임스탬프 스키마 고정**:
   - 시선 모듈이 단일 좌표만 덮어쓰지 않고 `(stamp, mode["screen"|"ray3d"], uv_norm, ray_origin_base, ray_dir_base, confidence, is_fixation)`을 발행하도록 맞추면, S1(화면 시선), S3(실공간 TSDF 교차), S4(VLA 멀티모달 입력)까지 메시지 변경 없이 그대로 사용됩니다.
2. **`ObjectAffordanceResolver` 플러그인 경계 분리**:
   - 현재 `robot_tasks.py` 내부의 평탄한 `OBJECT_CONSTRAINT_PRESETS` 사전을 `resolve_affordance(target, action, robot_state) -> (GraspPartSpec, Constraints, PreManipulationSkill)` 함수 경계로 분리해 두면, S2(YAML 규칙) → S3(MOKA VLM 추론기) 교체가 1개 어댑터 교체로 끝납니다.
3. **사람 개입(Intervention) 플래그 MCAP 기록**:
   - 태스크 실행 도중 운영자가 `STOP` 후 HMI 3D 트랙패드/WASD 조그로 자세를 보정했을 때 `/cobot2/task_event`에 `"event": "human_intervention_delta"`를 남겨 두면, S4(DART 복구 모방학습)와 S5(HIL-SERL 리플레이 버퍼)의 핵심 교정 데이터로 즉시 재활용됩니다.

---

## 7. 고차원 암묵적 의도 · 대체 도구 추론 및 가림 물체 능동 탐색 (Mechanical Search)

`"A를 가져다 줘"`, `"B를 C에 둬 줘"` 같은 명시적 지시를 넘어, **`"목마른데 마실 것 좀 줘"`**, **`"종이 자를 것 좀 줘"`**처럼 목표 객체가 생략된 **욕구·기능 중심 발화(Implicit / Functional Instruction)**와, 필요한 물건이 **다른 물체 뒤나 아래에 가려져 보이지 않는 상황(Partial / Full Occlusion)**을 해결하는 체화 추론(Embodied Reasoning) 구조입니다.

```mermaid
flowchart TD
    Utter["암묵적 발화 + 선택적 시선 · 예: 목마른데 마실 것 좀 줘 / 종이 자를 것 좀 줘"]
    Need["1. 욕구 · 물리 기능 분해 (Functional Decomposition) · 요구 물성: 액체 용기 / 날 또는 직선 강체 모서리"]
    Scan["2. 현재 관측 장면 & 기억 그래프 대조 · 가시 객체 + 이전 스캔 기억 (Object Permanence)"]
    Rank["3. 기능 x 실행가능성 x 보조안전도 채점 (SayCan + Safety) · Score = S_func * P_can * S_safe * P_gaze"]
    KnowNo{"4. 불확실성 정렬 게이트 (KnowNo 예측 집합 크기)"}

    Act["단일 안전 후보 확정 (후보 1개) · 즉시 실행 (예: 물병 HANDOVER)"]
    Ask["복수 대안 또는 위험 도구 포함 (후보 2개 이상 / 칼) · 객관식 확인 질문 (칼 vs 자)"]
    Search["가시 후보 없음 (탐색 필요) · 5. 3단계 가림 물체 능동 탐색 (Mechanical Search)"]

    NBV["Level A: 비접촉 가림 그림자 NBV 탐색 (PEEK_AROUND) · 사각지대로 손목 D435i 측면 이동"]
    Mech["Level B: 물리적 가림막 제거 (CLEAR_BLOCKER / RoboEXP) · 앞 상자 이동 후 재관측"]

    Utter --> Need
    Need --> Scan
    Scan --> Rank
    Rank --> KnowNo
    KnowNo -->|"후보 1개 & 안전"| Act
    KnowNo -->|"후보 2개 이상 또는 위험도구"| Ask
    KnowNo -->|"현재 시야에 후보 없음"| Search
    Search --> NBV
    NBV -->|"발견 & 진입 가능"| Act
    NBV -->|"발견했으나 앞 물체가 가로막음"| Mech
    Mech --> Act
```

### 7.1 암묵적 의도 해석과 대체 도구 추론 (Functional Affordance & Tool Substitution)

기존 객체 검출 파이프라인은 발화에서 명사(`"물병"`, `"가위"`)를 찾지 못하면 실패합니다. 최신 체화 추론 연구는 **명사 매칭 대신 물리적 기능 속성(Functional & Geometric Properties) 매칭**으로 이 문제를 해결합니다.

1. **기능 속성 분해 + 물리 실행 가능성 결합 (*SayCan* Ahn et al., 2022; *GraspGPT* 2023; *SpatialVLM / TIGeR / VLMgineer* 2024–2026)**
   - 발화를 **`요구되는 물리 효과(Desired Effect)` → `충족 가능한 물성 조건 집합`**으로 먼저 변환합니다.
   - **사례 A (`"목마른데 마실 것 좀 줘"`)**:
     - 1순위(즉시 음용): `물 든 컵 / 텀블러` → `HANDOVER(keep_level=True)`
     - 2순위(밀봉 음료): `생수병 / 음료 캔` → `HANDOVER`
     - 3순위(**복합 계획 합성**): 테이블에 `빈 컵`과 `물병`만 있을 때 → `POUR_TILT(물병 → 빈 컵)` 후 `HANDOVER(컵)` 제안
   - **사례 B (`"종이 자를 것 좀 줘"` — 대체 도구 추론)**:
     - 정석 도구(`sharp_blade`): `가위(scissors)` ($S_{\text{func}}=0.98$), `커터칼(knife)` ($S_{\text{func}}=0.92$)
     - **대체 도구(`rigid + straight_thin_edge`)**: 가위가 없을 때 **`자(ruler)`**($S_{\text{func}}=0.75$)나 **`단단한 플라스틱 카드(card)`**($S_{\text{func}}=0.60$)는 직선 모서리를 대고 종이를 반듯하게 찢을 수 있는 물리적 대체재로 추론됩니다.
   - **보조공학 안전 가중 점수식**:
     $$\text{Score}(o_i, \text{skill}) = S_{\text{func}}(o_i \mid \text{Goal}) \times P_{\text{can}}(o_i, \text{RG2}) \times S_{\text{safe}}(o_i) \times P_{\text{gaze}}(o_i)$$
     - 날카로운 `칼`은 $S_{\text{safe}}$ 페널티가 부여되어 로봇이 독단으로 집어 건네지 못하게 막고(전달 시에도 반드시 날을 닫거나 손잡이가 사용자에게 향하도록 강제), 사용자가 말하면서 `자(ruler)` 쪽을 힐끗 보았다면 시선 우도 $P_{\text{gaze}}$가 결합되어 대체 도구 우선순위가 즉시 올라갑니다.

2. **할루시네이션 방지와 질문 시점 결정 (*KnowNo: Robots That Ask For Help*, Ren et al., CoRL 2023)**
   - LLM/VLM이 애매한 상황에서 멋대로 하나를 찍어 실행하는 문제를 막기 위해, **Conformal Prediction(적합 예측)** 기반 예측 집합 $\mathcal{C}(x) = \{c_j : \hat{p}(c_j) \ge 1 - \hat{q}_\alpha\}$의 크기로 자율 실행과 질문 여부를 결정합니다:
     - $|\mathcal{C}(x)| = 1$ & `S_safe` 통과 → 질문 없이 즉시 수행 (`"테이블 위 생수병을 가져다 드릴게요."`)
     - $|\mathcal{C}(x)| \ge 2$ 또는 위험 도구 포함 → 예측 집합 안의 후보만 묶어 **1회 객관식 확인** (`"가위가 보이지 않는데, 커터칼을 드릴까요, 아니면 대고 반듯하게 찢을 수 있는 자를 드릴까요?"`)
     - $\mathcal{C}(x) = \{c_{\text{search}}\}$ (현재 시야에 적합한 물체가 전혀 없음) → 아래 **7.2절 능동 가림 탐색**으로 자동 전환.

### 7.2 물체가 가려져 있을 때의 3단계 능동 탐색 (Active & Mechanical Search)

고정형 천장 카메라와 달리, **`M0609 + 손목 장착 D435i` 구성은 카메라 자체를 3차원 반구 어디로든 옮겨 사각지대를 들여다볼 수 있는 결정적 이점**이 있습니다. 연구 문헌(*Mechanical Search*, UC Berkeley; *POMDP 3D Object Search*, Zheng et al. 2023; *RoboEXP*, Jiang et al. CoRL 2024)은 이를 비접촉 탐색부터 물리적 탐색까지 3단계로 계층화합니다.

| 단계 | 기법 및 대표 논문 | 물리 접촉 | 동작 원리 (`cobot2` 기준) |
| --- | --- | :---: | --- |
| **Level 0.<br/>시공간 영속 기억 & 의미 사전확률** | **ConceptGraphs** *(ICRA 2024)*,<br/>**Semantic Mechanical Search** *(2024)* | 없음 | • 이전 `robot_scan` 또는 직전 에피소드에서 관측했던 객체 위치 기억(Object Permanence) 조회<br/>• 기억이 없으면 의미적 공존 확률(예: `"자는 책·트레이 옆이나 큰 상자 뒤 바닥에 납작하게 가려져 있을 확률이 높음"`)로 탐색 우선 구역 선정 |
| **Level 1.<br/>가림 그림자 계산 & 비접촉 측면 관측 (`PEEK_AROUND`)** | **Next-Best-View (NBV)** /<br/>**3D Frustum Occlusion Shadow** | **없음 (안전 최우선)** | • 현재 `lookout` 카메라 중심에서 전경의 큰 물체(`snack_box` 등)가 작업대 바닥에 드리우는 **3D 광선 차단 그림자(Occlusion Shadow)** 영역을 계산<br/>• 그림자 격자를 가장 많이 해소하는 좌/우 사선 관측 자세로 손목 D435i만 이동해 뒤쪽 숨은 물체를 비접촉 발견 |
| **Level 2.<br/>상호작용 기계적 탐색 (`CLEAR_BLOCKER` / `RoboEXP`)** | **Mechanical Search** *(Danielczuk et al.)*,<br/>**RoboEXP** *(Action-Conditioned Scene Graph, CoRL 2024)* | 있음 | • 측면 관측 결과 타깃을 찾았으나 앞 물체가 파지 회랑(`W_clear`)을 막고 있는 경우 `(앞 상자)-[:BLOCKING]->(타깃)` 간선 생성<br/>• 앞 상자를 먼저 빈 임시 구역에 옮기거나(`PLACE_AT`) 옆으로 민 뒤(`PUSH_SLIDE`), 드러난 타깃을 파지 (`뚜껑/서랍`은 개방 후 내부 재관측) |

### 7.3 `cobot2`에서 실제로 구현·시연 가능한 경량 프로토타입 3종 분석

전체 POMDP나 대형 모델을 처음부터 구축하지 않고도, **현재 `cobot2`에 이미 완성된 모듈(`cobot2_perception` 3D 역투영/회랑 간극 + `cobot2_control` `ArmStep`/`PLACE_AT`/`PUSH_SLIDE` + Gazebo 일상 월드)** 위에 얹어 단기간(각 0.5~2일) 내에 연구·발표급 데모를 만들 수 있는 프로토타입 3가지입니다.

#### 프로토타입 A (`Proto-A`, 난이도 ★☆☆): `KnowNo` 기반 암묵적 의도 & 대체 도구 추론 플래너
- **구현 방법**:
  1. 현재 검출된 객체 목록(`SceneInventory`: 라벨, 실측 `W×L×H`, 세장비)과 사용자 발화를 구조화 VLM/LLM API(오프라인 시 YAML 기능 속성 그래프 폴백)에 전달해 후보별 `(기능 적합도, 대체 사용 근거, 안전도)` JSON 점수를 산출합니다.
  2. 점수 분포에 `KnowNo` 임계값을 적용해 **즉시 실행 / 대체 도구 제안 질문 / 탐색 전환** 3갈래로 분기합니다.
- **시연 시나리오**: Gazebo/실기 테이블에 `가위`를 빼고 `자(ruler)`·`카드`·`물병`·`과자상자`만 둔 상태에서 `"종이 자를 것 좀 줘"` 입력 → 로봇이 `자`의 직선 강체 모서리 어포던스를 추론해 제안·확인 후 손잡이 여유 공간을 남기고 `HANDOVER` 수행.

#### 프로토타입 B (`Proto-B`, 난이도 ★★☆): 2.5D 가림 그림자 맵(Occlusion Shadow) + 손목 D435i `PEEK_AROUND`
- **구현 방법**:
  1. 외부 무거운 복셀 엔진 없이 NumPy 약 100줄로 작업대(`X: 200~650, Y: -350~350 mm`)를 `20×20 mm` 격자로 나누고, D435i 깊이 점군 광선을 투영해 각 칸을 **`관측된 빈 바닥(초록)` / `전경 물체(노랑)` / `전경 물체에 가려진 미관측 그림자(보라)`** 3상태 지도로 실시간 생성·시각화합니다.
  2. 찾는 물체가 없으면 보라색 그림자 면적이 가장 큰 구역을 측면에서 내려다보는 좌/우 보조 관측 포즈(`lookout_left`, `lookout_right`)로 `ArmStep` 이동 후 재검출합니다.
- **시연 시나리오**: 큰 `과자상자(snack_box)` 바로 뒤에 낮은 `약통`이나 `자`를 완전히 숨겨 둔 상태에서 `"마실 약 좀 줘"` 입력 → 정면 `lookout` 미발견 → **가림 그림자 지도 생성(시각 자료 출력)** → 손목 카메라가 우측 사선으로 자동 이동(`PEEK_AROUND`)해 숨은 약통 발견 및 파지!

#### 프로토타입 C (`Proto-C`, 난이도 ★★★): `RoboEXP` 경량 그래프 기반 가림막 선제 제거 (`CLEAR_BLOCKER`)
- **구현 방법**:
  1. `Proto-B`의 측면 관측으로 타깃 위치를 파악했으나, 전경 물체와의 거리/회랑 간극 검사(`compute_corridor_clearance_m`)에서 그리퍼 진입 불가(`BLOCKING`) 판정이 나오면 2단계 서브골 `[PLACE_AT(전경 방해물 → safe_drop/빈 구역), HANDOVER(타깃)]`을 자동 합성합니다.
  2. **신규 저수준 제어 코드 추가 0줄**: 이미 검증 완료된 `PLACE_AT`, `PUSH_SLIDE`, `RefineGrasp`, `HANDOVER` 시퀀스를 그대로 재조합해 실행합니다.
- **시연 시나리오**: 큰 상자가 약통 앞을 바짝 가로막고 있는 상태에서 명령 입력 → 측면 `PEEK_AROUND`로 약통 위치 확인 → `"앞의 상자가 약통을 가로막고 있어 옆으로 먼저 치우겠습니다"` 안내 → 상자를 옆 빈 구역으로 이동 → 드러난 약통을 2스텝 정밀 파지해 사용자에게 전달.

---

## 8. 핵심 참고 논문 및 오픈소스 레퍼런스

- **시선 + 언어 + 공유 자율성 (Assistive Multimodal HRI)**
  - Admoni & Srinivasa, *Predicting User Intent Through Eye Gaze for Shared Autonomy* (HARMONIC Dataset & Bayesian Goal Inference, HRI / AAAI 2016–2017)
  - Cui, Sadigh et al., *GIRAF: Gesture-Informed Robot Assistance via Foundation Models* & 온라인 자연어 교정 공유 자율성 연구 (Stanford ILIAD Lab, 2023–2024)
  - *GAMMA: Gaze Assisted Manipulation for Modular Autonomy* (Egocentric/External Gaze + VLM Tabletop Manipulation, 2024)
- **태스크 지향 부위 어포던스 & VLM 키포인트 제약 (Affordance & Spatial Grounding)**
  - Murali et al., *Same Object, Different Grasps: Data and Semantic Knowledge for Task-Oriented Grasping (TaskGrasp)* (CoRL 2020)
  - Tang et al., *GraspGPT: Leveraging Semantic Knowledge from a Large Language Model for Task-Oriented Grasping* (IEEE RA-L 2023) & *FoundationGrasp* (IEEE TASE 2025)
  - Liu et al., *MOKA: Open-World Robotic Manipulation through Mark-Based Visual Prompting* (RSS / arXiv 2024)
  - Huang et al., *ReKep: Spatio-Temporal Reasoning of Relational Keypoint Constraints for Robotic Manipulation* (CoRL 2024)
  - Huang et al., *VoxPoser: Composable 3D Value Maps for Robotic Manipulation with Language Models* (CoRL 2023)
- **암묵적 의도 · 불확실성 정렬 · 대체 도구 추론 & 가림 물체 능동 탐색 (Implicit Reasoning & Mechanical Search)**
  - Ahn et al., *Do As I Can, Not As I Say: Grounding Language in Robotic Affordances (SayCan)* (CoRL 2022)
  - Ren et al., *KnowNo: Robots That Ask For Help — Uncertainty Alignment for Large Language Model Planners* (CoRL 2023)
  - Gao et al., *VLMgineer: Vision Language Models as Robotic Toolsmiths* & *TIGeR: Tool-Integrated Geometric Reasoning* (대체 도구·기하 어포던스 추론, 2025–2026)
  - Danielczuk, Kurenkov, Balakrishna, Matl, Wang, Martín-Martín, Garg, Savarese, Goldberg, *Mechanical Search: Multi-Step Retrieval of a Target Object Occluded by Clutter* (ICRA 2019) & *Semantic Mechanical Search with Large Vision and Language Models* (2024)
  - Jiang, Huang, Wu et al., *RoboEXP: Action-Conditioned Scene Graph via Interactive Exploration for Robotic Manipulation* (CoRL 2024)
  - Zheng, Paul, Tellex, *Generalized Object Search in 3D Environments under Uncertainty* (POMDP 3D 가림 탐색, 2023)
- **모방학습 → 잔차 강화학습 · 사람 개입 실기 학습 (IL → Residual & HIL-RL)**
  - Chi et al., *Diffusion Policy: Visuomotor Policy Learning via Action Diffusion* (RSS 2023) / Zhao et al., *ACT: Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware* (RSS 2023)
  - Johannink et al., *Residual Reinforcement Learning for Robot Control* (ICRA 2019)
  - Yuan et al., *Policy Decorator: Model-Agnostic Online Refinement for Large Policy Model* (arXiv / ICLR 2024–2025)
  - Luo, Hu, Levine et al., *SERL & HIL-SERL: Precise and Dexterous Robotic Manipulation via Human-in-the-Loop Reinforcement Learning* (UC Berkeley RAIL, 2024–2025)
