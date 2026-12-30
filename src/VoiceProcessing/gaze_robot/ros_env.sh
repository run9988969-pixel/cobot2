# 로봇과 팀 메시지를 쓸 수 있게 하기. 로봇을 움직이는 프로그램을 켜기 전에 읽는다 (위치는 gaze_config.py 가 찾는다)
source "/opt/ros/${ROS_DISTRO:-jazzy}/setup.bash"
eval "$(python3 - "$(dirname "${BASH_SOURCE[0]}")" <<'PY'
import runpy, shlex, sys
c = runpy.run_path(sys.argv[1] + "/gaze_config.py")
for f in (c["TEAM_SETUP"], c["ROBOT_SETUP"]):       # 나중에 읽은 것이 먼저 쓰인다
    if f:
        print("source", shlex.quote(str(f)))
PY
)"
