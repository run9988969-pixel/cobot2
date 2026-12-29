# 로봇과 팀 메시지를 쓸 수 있게 하기 (gaze_panel.py 가 촬영 프로그램을 켜기 전에 읽는다)
eval "$(python3 - "$(dirname "${BASH_SOURCE[0]}")" <<'PY'
import runpy, shlex, sys
c = runpy.run_path(sys.argv[1] + "/gaze_config.py")
for f in (c["ROBOT_SETUP"], c["TEAM_SETUP"]):
    if f.exists():
        print("source", shlex.quote(str(f)))
PY
)"
