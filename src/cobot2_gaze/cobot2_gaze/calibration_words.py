"""캘리브레이션 창에 나오는 글과 모양."""

# 항목, 제목, 언제 필요한지
ITEMS = [("table", "테이블 촬영", "로봇이 테이블을 촬영해 지도를 만듭니다. 박스까지 함께 찍습니다.\n물건을 치우고 하면 전선 위치도 갱신합니다.  다시 할 때: 테이블이나 전선을 옮김"),
         ("wall", "벽 촬영", "로봇이 앞쪽 벽을 촬영해 지도를 만듭니다.\n다시 할 때: 로봇이나 벽을 옮김, 벽에 붙인 것이 바뀜"),
         ("webcam", "웹캠 위치", "웹캠이 어디에 있는지 찾습니다. 사람이 웹캠 앞에 서야 합니다.\n다시 할 때: 웹캠을 옮기거나 돌림"),
         ("gaze", "시선 (로봇 카메라 렌즈 보기)", "보는 사람의 눈에 맞춥니다. 로봇이 카메라를 네 곳에서 보여 줍니다.\n다시 할 때: 사람이 바뀜, 웹캠 위치를 다시 보정함")]
# scan_node가 알려 주는 말 → 사람이 할 일 (오른쪽, 왼쪽은 그 사람의 것)
FACE = {"right": "오른쪽으로 조금 움직이세요  →", "left": "←  왼쪽으로 조금 움직이세요", "back": "뒤로 조금 물러나세요",
        "closer": "앞으로 조금 오세요", "lower": "자세를 조금 낮추세요", "higher": "자세를 조금 높이세요",
        "rs-none": "로봇 카메라에 얼굴이 안 보입니다. 아래 화면을 보며 움직이세요", "wc-none": "웹캠에 얼굴이 안 보입니다. 웹캠 앞에 서세요",
        "none": "얼굴이 안 보입니다. 웹캠 앞에 서세요", "no-image": "카메라 영상을 기다리는 중입니다"}
STYLE = """
* { font-family: 'Noto Sans CJK KR', 'NanumGothic', sans-serif; font-size: 15px; color: #1d2330; }
QMainWindow, QDialog, QMessageBox { background: #f3f5f8; }
QFrame#card { background: white; border: 1px solid #d9dee7; border-radius: 10px; }
QLabel#title { font-size: 24px; font-weight: 700; }
QLabel#head { font-size: 17px; font-weight: 700; }
QLabel#small { color: #5b6578; font-size: 13px; }
QCheckBox { font-size: 17px; font-weight: 600; spacing: 10px; }
QCheckBox::indicator { width: 22px; height: 22px; }
QFrame#line { background: #e6eaf0; max-height: 1px; border: none; }
QPushButton { background: white; border: 1px solid #b9c2d0; border-radius: 8px; padding: 11px; font-weight: 600; }
QPushButton:hover { background: #eef2f8; }
QPushButton:disabled { color: #a3abb8; background: #eceff3; border-color: #dde2ea; }
QPushButton#go { background: #1f6feb; color: white; border: none; font-size: 20px; }
QPushButton#flat { border: none; background: transparent; color: #1f6feb; padding: 4px 8px; }
QPushButton#go:disabled { background: #b9cdee; color: white; }
QPushButton#stop { background: #d1242f; color: white; border: none; font-size: 20px; }
QPushButton#stop:disabled { background: #e7c3c6; color: white; }
QPlainTextEdit { background: #11151c; color: #d7dde8; font-family: 'DejaVu Sans Mono', monospace; font-size: 12px; border-radius: 8px; }
QProgressBar { border: 1px solid #c8d0dc; border-radius: 6px; text-align: center; background: white; height: 22px; }
QProgressBar::chunk { background: #8db8f5; border-radius: 5px; }
"""
HELP = """
<p style="color:#b3261e; font-weight:600;">위험하면 이 창의 '정지'가 아니라 비상정지를 누르세요.</p>
<h3>순서</h3>
<ol>
<li>맨 위에서 <b>시선을 쓸 사람</b>(코드)과 <b>안경</b>을 고릅니다. 시선 보정은 사람과 안경마다 따로 저장됩니다.</li>
<li>필요한 항목은 미리 체크되어 있습니다. <b>시작</b>을 누릅니다.</li>
<li>로봇이 안전하게 움직일 수 있는지 먼저 계산합니다. 이때 로봇은 움직이지 않습니다.</li>
<li>확인 창에 체크하고 <b>로봇 시작</b>을 누르면 로봇이 촬영합니다. 비상정지를 잡고 계세요.</li>
<li>사진의 <b>초록 표시가 웹캠 위에</b> 있는지 확인합니다. 아니면 사진에서 웹캠을 클릭합니다.</li>
<li>화면이 시선 보정으로 바뀝니다.</li>
</ol>
<h3>웹캠 위치: 사람이 할 일</h3>
<p>웹캠 앞에 서 있다가 소리에 맞춥니다. 로봇이 멈추면 이 창에 두 카메라의 화면이 나옵니다.
얼굴 네모가 <b>둘 다 초록색</b>이 되도록 자리를 맞춥니다. 화면은 거울처럼 보입니다. 30초 안에 안 되면 촬영을 건너뜁니다.<br>
<b>삐삐</b> = 준비 &nbsp;&nbsp; <b>낮은 삐</b> = 자리를 옮기세요<br>
<b>긴 삐</b> = 웹캠을 보고 가만히 &nbsp;&nbsp; <b>삐삐삐</b> = 끝</p>
<h3>시선: 사람이 할 일</h3>
<ol>
<li>비상정지를 들고 웹캠 앞 평소 자리에 섭니다. 바뀐 화면에서 <b>스페이스</b>를 누르면 로봇이 카메라를 보여 줍니다.</li>
<li>화면이 아니라 <b>로봇 카메라의 렌즈</b>를 보면서 스페이스를 누르고, <b>소리가 날 때까지</b> 2초쯤 계속 봅니다.</li>
<li>스페이스를 누르면 다음 자리로 갑니다. 모두 <b>네 곳</b>입니다. 움직이는 동안 아무 키나 누르면 멈춥니다.</li>
<li>끝나면 로봇이 대기 자세로 가고 저장됩니다. 실시간 보기에서 "맞나요?"에 답한 곳도 보정에 더해져 점점 잘 맞습니다.</li>
</ol>
<h3>안 될 때</h3>
<p>"먼저 꺼 주세요"가 나오면 그 프로그램을 끕니다. 로봇은 자동(Auto) 모드여야 합니다.</p>
<p>조그 창은 켜 두어도 됩니다. 대신 스캔 중에는 <b>누르지 마세요.</b> 로봇이 움직이면 스캔이 멈춥니다. 스캔을 멈출 때는 이 화면의 <b>정지</b>를 누르세요.</p>
"""
