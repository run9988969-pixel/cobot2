"""`scripts/start_gaze_app.sh` 검증. 가짜 ros2, pgrep, 터미널만 쓴다. 실제 노드와 로봇은 쓰지 않는다."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import subprocess

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/start_gaze_app.sh"
ROBOT = ["/dsr01/dsr_controller2", "/camera"]
EXECUTOR = "/cobot2_task_executor"
LOCAL = dict(ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", ROS_DOMAIN_ID="4")
TOOLS = {
    "ros2": """if [[ $1 == node ]]; then cat "$T/nodes"; else echo "ros2 $*" >> "$T/did"; echo "key ${OPENAI_API_KEY:-none}" >> "$T/did"; fi""",
    "gnome-terminal": """echo "terminal $*" >> "$T/did"; [[ -e "$T/broken" ]] || echo /cobot2_task_executor >> "$T/nodes" """,
    "pgrep": """while IFS=$'\\t' read -r pid name; do [[ "$name" =~ ${!#} ]] && echo "$pid" && found=1; done < "$T/processes"; [[ -n "$found" ]]""",
    "zenity": """echo "tell $*" >> "$T/did" """,
    "sleep": "",
}


@pytest.fixture
def start(tmp_path):
    shutil.copy(SCRIPT, tmp_path)
    (tmp_path / "ros_env.sh").write_text('echo "env $*" >> "$T/did"\n')
    (tmp_path / "bin").mkdir()
    for name, body in TOOLS.items():
        f = tmp_path / "bin" / name
        f.write_text("#!/bin/bash\n" + body + "\n")
        f.chmod(0o755)
    running = []

    def run(nodes, processes=(), args=("local", "4"), settings="", paths=True, **more):
        """processes: (명령줄, 환경변수). 돌려주는 것: (끝난 값, 한 일들)"""
        lines = []
        for name, env in processes:
            running.append(subprocess.Popen(["/usr/bin/sleep", "60"], env=env))
            lines.append(f"{running[-1].pid}\t{name}\n")
        (tmp_path / "nodes").write_text("".join(n + "\n" for n in nodes))
        (tmp_path / "processes").write_text("".join(lines))
        (tmp_path / "did").write_text("")
        env = dict(os.environ, T=str(tmp_path), PATH=f"{tmp_path / 'bin'}:{os.environ['PATH']}", XDG_RUNTIME_DIR=str(tmp_path), DISPLAY=":0", COBOT2_GAZE_APP_ENV=str(tmp_path / "app.env"), **more)
        (tmp_path / "app.env").write_text(settings)
        if "OPENAI_API_KEY" not in more:
            env.pop("OPENAI_API_KEY", None)
        r = subprocess.run(["bash", str(tmp_path / SCRIPT.name), *([str(tmp_path), "/bin/true"] if paths else []), *args], env=env, capture_output=True, text=True, timeout=30)
        return r.returncode, (tmp_path / "did").read_text()
    yield run
    for p in running:
        p.kill()
        p.wait()


def test_starts_the_executor_once_then_the_app(start):
    code, did = start(ROBOT, [("ros2 launch m0609_rg2_bringup bringup.launch.py", LOCAL)])
    assert code == 0 and "tell" not in did and did.count("terminal") == 1 and "--executor local 4" in did
    assert did.index("terminal") < did.index("ros2 launch cobot2_gaze app.launch.py")


def test_running_executor_is_not_started_again(start):
    code, did = start([*ROBOT, EXECUTOR], [("/x/lib/cobot2_control/task_executor_node", LOCAL)])
    assert code == 0 and "terminal" not in did and "tell" not in did and "app.launch.py" in did


def test_executor_of_another_computer(start):
    code, did = start([*ROBOT, EXECUTOR], args=("unicast", "4"))
    assert code == 0 and "terminal" not in did and "다른 컴퓨터" in did and "app.launch.py" in did


@pytest.mark.parametrize("node", ["/dsr01/gz/controller_manager", "/dsr01/gazebo_connection", "/cobot2_gz_bridge", "/gz_rg2_bridge"])
def test_simulation_in_the_same_network(start, node):
    code, did = start([*ROBOT, node])
    assert code == 1 and "시뮬레이션" in did and "terminal" not in did and "app.launch.py" not in did


def test_robot_is_off(start):
    code, did = start(["/camera"])
    assert code == 0 and "브링업이 꺼져" in did and "terminal" not in did and "app.launch.py" in did


@pytest.mark.parametrize("env", [dict(LOCAL, CYCLONEDDS_URI="file:///x.xml"), dict(LOCAL, ROS_AUTOMATIC_DISCOVERY_RANGE="SUBNET"), dict(LOCAL, ROS_DOMAIN_ID="7")])
def test_other_network_setting(start, env):
    code, did = start(ROBOT, [("ros2 launch m0609_rg2_bringup bringup.launch.py", env)])
    assert code == 1 and "통신 설정이 다른" in did and "로봇 브링업" in did and "terminal" not in did and "app.launch.py" not in did


def test_executor_that_does_not_start(start, tmp_path):
    (tmp_path / "broken").touch()
    code, did = start(ROBOT)
    assert code == 0 and "켜지지 않았습니다" in did and "app.launch.py" in did


def test_second_click_and_wrong_arguments(start, tmp_path):
    with open(tmp_path / "cobot2_gaze_app.lock", "w") as f:
        import fcntl
        fcntl.flock(f, fcntl.LOCK_EX)
        code, did = start(ROBOT)
        assert code == 1 and "이미 켜져" in did and "app.launch.py" not in did
    assert start(ROBOT, args=("lan", "4")) == (2, "")


def voice_settings(folder, **more):
    (folder / "wake.tflite").touch()
    (folder / "key").write_text("OTHER=1\nOPENAI_API_KEY=test-key\n")
    d = {"GAZE_DATA": folder, "GAZE_PYTHON": "/bin/true", "WAKE_WORD_MODEL": folder / "wake.tflite", "OPENAI_KEY_FILE": folder / "key", **more}
    return "".join(f'{k}="{v}"\n' for k, v in d.items())


def test_one_command_starts_gaze_and_voice(start, tmp_path):
    code, did = start([*ROBOT, EXECUTOR], args=(), paths=False, settings=voice_settings(tmp_path))
    assert code == 0 and "env unicast 4" in did and f"data_dir:={tmp_path}" in did and "OPENAI_API_KEY가 없어" not in did
    assert "voice:=true" in did and "wake.tflite" in did and "key test-key" in did
    assert not [a for a in did.split() if a.endswith(":=")]                # launch는 빈 값을 받지 않는다


def test_without_voice_settings_only_the_app(start):
    code, did = start([*ROBOT, EXECUTOR])
    assert code == 0 and "app.launch.py" in did and "voice:=true" not in did


def test_voice_is_never_started_twice(start, tmp_path):
    s = voice_settings(tmp_path)
    code, did = start([*ROBOT, EXECUTOR, "/voice_gateway_node"], settings=s)
    assert code == 0 and "app.launch.py" in did and "voice:=true" not in did
    code, did = start([*ROBOT, EXECUTOR], [("/x/lib/voice_processing/voice_app --ros-args", LOCAL)], settings=s)
    assert code == 0 and "예전 음성" in did and "app.launch.py" in did and "voice:=true" not in did


def test_voice_problems_do_not_block_the_app(start, tmp_path):
    code, did = start([*ROBOT, EXECUTOR], settings=voice_settings(tmp_path, SPEECH_DIR="/no/such"))
    assert code == 0 and "/no/such" in did and "app.launch.py" in did and "voice:=true" not in did
    code, did = start([*ROBOT, EXECUTOR], settings=voice_settings(tmp_path, OPENAI_KEY_FILE=""))
    assert code == 0 and "OPENAI_API_KEY가 없어" in did and "voice:=true" in did and "key none" in did
