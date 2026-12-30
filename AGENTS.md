# cobot2 — Onboarding & Agent Briefing Guide

This repository uses standard ROS 2 Jazzy packages under `src/` for Doosan **M0609** + OnRobot **RG2** + wrist **RealSense D435i** manipulation.

## First Action After `git fetch`
Before running code or proposing edits, read and brief the user on:
1. **Environment setup first**: [`docs/team_setup_guide.md`](docs/team_setup_guide.md) (Steps 1–6) and [`docs/user_guide.html`](docs/user_guide.html).
2. **Architecture & interface contract**: [`docs/interface_contract.md`](docs/interface_contract.md) (canonical `cobot2_msgs` contracts, layer boundaries, legacy JSON adapters, safety transitions).
2. **Driver fork dependency**: `~/cobot2_ws/src/onrobot-ros2` must track `https://github.com/jsbzzz/onrobot-ros2.git` branch `feat/rg2-status-and-action` (fixes register `268` status bitmask, swapped `ggwd`/`gwdf`, `pymodbus 3.x` `restartPowerCycle`, concurrent goal rejection).
3. **Mandatory DDS isolation (prevents `DRCF 3014` & `Modbus 502` timeouts)**:
   - Single PC (Gazebo, Mock, or single-PC real hardware): run `source scripts/ros_env.sh local` in every terminal (`ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST`, `CYCLONEDDS_URI` unset).
   - Multi-PC sharing a switch/router with M0609 (`192.168.1.100`) and RG2 (`192.168.1.1`): copy [`config/cyclonedds/cyclonedds_unicast.xml`](config/cyclonedds/cyclonedds_unicast.xml) to `~/.config/cyclonedds/cyclonedds_unicast.xml`, fill only PC IPs in `<Peers>`, and run `source scripts/ros_env.sh unicast`. Do **not** use `AllowMulticast=true` on a shared robot LAN.
4. **Doosan RT topic rate**: `dsr_controller2.yaml` uses `use_rt_topic_pub: true`, `rt_timer_ms: 20` (50 Hz), with duplicate `actual_joint_position` removed.

## Summary of 2026-12-26~28 Updates (`feat/robot-tasks-share`)
- **Package layout**: `cobot2_msgs`, `cobot2_perception`, `cobot2_control`, `cobot2_hmi`, `cobot2_sim`, `universal_seg_tools`. *(Further internal modularization of `robot_tasks.py` / `grasp_math.py` and final cross-package interface alignment are planned next.)*
- **Perception (`cobot2_perception`)**:
  - Default `grasp_algorithm=local_antipodal` (`grasp_selector.py`): pure-NumPy/OpenCV `distanceTransform` medial-ridge anchors + `±10 mm` local cross-section + corridor clearance sweep (real D435i 5-case MAE `19.12 → 4.16 mm`). Legacy `pca_2d` remains selectable via dynamic parameter for A/B comparison.
  - 3D depth-discontinuity connected components (`14 mm`) + physical-radius 2-zone self-rim/stereo-bleed filter (`inner 3.0 mm`, `bleed 5.5 mm` with `z_p90 <= floor + 26 mm`).
  - URDF STL 7-link RG2 self-filter + 2-step close-range `RefineGrasp.srv`.
  - Lazy on-demand JPEG / 12-byte-header PNG decoding (`--compressed`) to prevent CPU saturation.
- **Control & Tasks (`cobot2_control`)**:
  - Unified `ArmStep` + `GripStep` primitives, `ExecuteTask` / `ManualMove` Actions, 7 tasks (`RETURN_LOOKOUT`, `HANDOVER`, `PLACE_AT`, `PLACE_ON_OBJECT`, `TIDY`, `PRESS`, `PUSH_SLIDE`).
  - `GRASP_MISSED` empty-close slip detection (`width <= 4.0 mm` except thin labels), `PUSH_SLIDE` perpendicular yaw alignment + `W/2 + 9 mm` offset, `zones_real.yaml` separated from Gazebo `zones.yaml` (`floor_z_mm=29.5`, `min_z_mm=31.0`, `safe_drop Z=38.0`).
  - `SHORT_STOP` startup grace fix (`robot_state == 2` priority + `acc` ramp-up).
- **HMI (`cobot2_hmi`)**:
  - Typed bridge methods (`send_lookout`, `send_jog_pose`, `send_jog_joint`, `send_move_pose`, `send_move_above_point`, `send_move_gripper`) with `RuntimeParamUpdate` and `Pixel3DResult` dataclasses (no hidden default overrides; `None` sends `0.0` so server Dynamic Parameters remain the single source of truth).
  - Per-row `[적용]`, dirty-only `[변경분 적용 (N건)]`, startup `GetParameters` auto-sync + `[서버 동기화]` button, `_send_task` passes `constraints=None`.
  - `base_link` default manual jog, WASD/3D trackpad, 6-DoF hemisphere dial & `Zg` bar, `12 Hz` decode throttle, clean `SIGINT` exit.

## Quick Verification Commands
```bash
# Single-PC isolated regression test (unit + live ROS 2 services/actions)
source scripts/ros_env.sh local 99
pytest tests/test_canonical_closed_loop.py -v

# Real-hardware read-only preflight check (0 mm robot motion)
source scripts/ros_env.sh local 4
ros2 run cobot2_control real_hw_assistant --check-only --compressed --tcp-z-mm 208.0 --expected-tcp GripperDA_v2
```

## Safety & Repository Boundaries
- Never overwrite real teach-pendant TCP (`GripperDA_v2`) or payload (`~1.4 kg`) settings from code.
- Keep robot/gripper control on canonical ROS 2 interfaces (`/dsr01/dsr_controller2/*`, `/onrobot/*`); avoid direct Modbus bypasses without team agreement.
- Do not commit large `.mcap` bags (`bag/`), local experiment dumps (`runs/`), or model weights (`*.pt`).

## Integration Architecture & Zero-New-Debt Gate (Mandatory for All Contributors)
- **Strict layer separation**: Keep pure Python domain logic, ROS 2 node wrappers/adapters, GUI (`cobot2_hmi`), and simulation (`cobot2_sim`) decoupled. Do not fuse GUI windows, robot motion, and perception/voice inference into one process.
- **Single control authority & zero non-canonical shortcuts**: Robot/gripper motion must route through `cobot2_control` (`ExecuteTask` / `ManualMove` / `/cobot2/emergency_stop`). Do not introduce duplicate code copies, `/dev/shm` temp-file IPC, hardcoded user/venv paths, or shell `subprocess` coupling across packages.
- **Canonical contracts at the boundary**: New and subsequent development must implement `cobot2_msgs` typed interfaces directly (`docs/interface_contract.md`); propose undefined contracts before adding custom JSON topics. Legacy JSON string adapters (`/gaze/confirmed`, `/table/objects`, `/voice/keyword`) exist only as temporary transition bridges for pre-existing parallel branches and should be removed once migrated. For voice processing, keep parsing **inside** the headless voice node and publish typed ordered events (`VoiceEvent` / topics); any CLI injection service (`SubmitUtterance.srv`, etc.) serves only as an input port that triggers the same internal parse-and-publish path when no microphone is present.
- **Standard package & directory layout**: Place new code inside standard ROS 2 packages under `src/<pkg>/` and update `package.xml` / `setup.py` / configs in the same change.
- **Zero-New-Debt & unit review gate**: Existing recorded tech debt (`docs/known_issues_and_backlog.md`) may remain deferred, but **no new structural debt or interface shortcut may be introduced**. At the end of every integration work unit, review, report, and record the 5-point check (layer separation, process/control boundary, canonical interface contract, directory/package hygiene, zero new debt).
- **Conservative sim profile before Real-to-Sim data**: Until physical M0609+RG2+D435i calibration data is collected, parameterize simulation (Gazebo/Isaac Sim) with conservative noise/error/latency margins rather than ideal zero-noise values (see [`docs/closed_loop_orchestrator_plan.md`](docs/closed_loop_orchestrator_plan.md)).
