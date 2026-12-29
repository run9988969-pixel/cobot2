"""화면 모듈. 사진마다 만든 두 장(전체 객체, gaze에서 가장 가까운 객체)을 넘겨 보여 준다.

사진 계산은 run.sh 가 따로 하므로 음성 화면은 멈추지 않는다. 최신 사진을 보고 있을 때
새 사진이 들어오면 저절로 바뀌고, 지난 사진을 보고 있을 때는 그대로 둔다.
"""
import logging

from PyQt5.QtCore import QProcess, Qt, QTimer
from PyQt5.QtGui import QPixmap
from PyQt5.QtWidgets import (
    QFrame, QHBoxLayout, QLabel, QPushButton, QShortcut, QSizePolicy, QVBoxLayout, QWidget)

from picture_point.draw import draw_all, draw_near, first_point, load_result, summary
from picture_point.move_point import middle, next_object
from picture_point.paths import SOURCE, all_pictures, has_result, result_path

log = logging.getLogger("voice.picture")    # 음성 화면의 로그 칸과 로그 파일에 함께 남는다
TITLES = ("전체 객체", "gaze에서 가장 가까운 객체")
CHECK_MS = 2000                             # 새 사진이 있는지 보는 간격


class PictureView(QLabel):
    """칸 크기에 맞춰 비율대로 줄여 보여 주는 사진"""

    def __init__(self):
        super().__init__(alignment=Qt.AlignCenter)
        self.setMinimumSize(320, 180)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Ignored)
        self.picture = QPixmap()

    def show_picture(self, image):
        self.picture = QPixmap.fromImage(image)
        self.fit()

    def show_text(self, text):
        self.picture = QPixmap()
        self.setText(text)

    def fit(self):
        if not self.picture.isNull():
            self.setPixmap(self.picture.scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.fit()


class PicturePanel(QWidget):
    def __init__(self):
        super().__init__()
        self.pictures = []          # 모든 사진. 찍은 순서
        self.picture = None         # 지금 보여 주는 원본 사진
        self.working = None         # 지금 계산하는 원본 사진
        self.process = None
        self.result = None          # 지금 사진의 객체 목록
        self.pointed = None         # 지금 가리키는 (객체 순서, 점)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(14)

        row = QHBoxLayout()
        self.before_button = QPushButton("◀ 이전", clicked=lambda: self.move_by(-1))
        self.next_button = QPushButton("다음 ▶", clicked=lambda: self.move_by(1))
        self.latest_button = QPushButton("최신 사진", clicked=self.show_latest)
        self.place = QLabel(objectName="hint")
        for widget in (self.before_button, self.next_button, self.place):
            row.addWidget(widget)
        row.addStretch()
        row.addWidget(self.latest_button)
        layout.addLayout(row)
        QShortcut(Qt.Key_Left, self, lambda: self.move_by(-1))
        QShortcut(Qt.Key_Right, self, lambda: self.move_by(1))

        self.views, self.captions = [], []
        for title in TITLES:
            frame = QFrame(objectName="card")
            inside = QVBoxLayout(frame)
            inside.setContentsMargins(18, 14, 18, 14)
            inside.setSpacing(10)
            caption, view = QLabel(title, objectName="caption"), PictureView()
            inside.addWidget(caption)
            inside.addWidget(view, 1)
            layout.addWidget(frame, 1)
            self.views.append(view)
            self.captions.append(caption)
        self.show_text("사진을 찾는 중입니다")
        self.show_place()
        self.timer = QTimer(self, interval=CHECK_MS, timeout=self.check)
        self.timer.start()
        QTimer.singleShot(0, self.check)

    def show_text(self, text):
        for view, caption, title in zip(self.views, self.captions, TITLES):
            view.show_text(text)
            caption.setText(title)

    def show_place(self):
        """몇 번째 사진인지와 버튼 상태"""
        known = self.picture in self.pictures
        self.before_button.setEnabled(len(self.pictures) > 1)
        self.next_button.setEnabled(len(self.pictures) > 1)
        self.latest_button.setEnabled(bool(self.pictures) and self.picture != self.pictures[-1])
        self.place.setText(
            f"{self.pictures.index(self.picture) + 1} / {len(self.pictures)}  ·  "
            f"{self.picture.parent.name}/{self.picture.name}" if known else "")

    def check(self):
        """사진 목록을 새로 읽는다. 최신 사진을 보고 있었을 때만 새 사진으로 바꾼다."""
        try:
            pictures = all_pictures()
        except OSError as error:
            log.warning("사진 폴더를 읽지 못함: %s", error)
            return
        if pictures == self.pictures and pictures:
            return
        on_latest = not self.pictures or self.picture == self.pictures[-1]
        self.pictures = pictures
        if not pictures:
            self.picture = self.result = self.pointed = None
            self.show_text("picture 폴더에 사진이 없습니다")
        elif on_latest or self.picture not in pictures:
            self.open(pictures[-1])
        self.show_place()

    def move_by(self, step):
        """이전이나 다음 사진. 끝에서 더 넘기면 반대쪽 끝으로 간다."""
        if self.picture in self.pictures:
            self.open(self.pictures[(self.pictures.index(self.picture) + step) % len(self.pictures)])

    def show_latest(self):
        if self.pictures:
            self.open(self.pictures[-1])

    def open(self, picture):
        """사진 하나를 보여 준다. 결과가 없으면 먼저 계산한다."""
        if picture == self.picture:
            return
        self.picture = picture
        self.result = self.pointed = None
        self.show_place()
        if has_result(picture):
            self.show_result()
            return
        self.show_text("객체를 찾는 중입니다…")
        if not self.process:        # 다른 사진을 계산하는 중이면 끝난 뒤 done 이 이어서 한다
            self.start(picture)

    def show_result(self):
        """두 장을 같은 객체 목록으로 그린다."""
        try:
            result = load_result(self.picture)
            images = draw_all(self.picture, result), draw_near(self.picture, result)
        except (OSError, ValueError, KeyError) as error:
            log.error("결과를 읽지 못함: %s", error)
            self.show_text("결과를 읽지 못했습니다. 로그를 확인해 주세요")
            return
        for view, image, caption, title, note in zip(
                self.views, images, self.captions, TITLES, summary(result)):
            view.show_picture(image)
            caption.setText(f"{title}  ·  {note}")
        self.result, self.pointed = result, first_point(result)

    def move_point(self, direction, count=1):
        """가리키는 객체를 그 방향으로 count번 옮긴다. 다른 사진으로 넘어가면 gaze부터 다시 시작한다.

        도중에 그 방향의 객체가 더 없으면 마지막 객체에서 멈춘다.
        """
        if not self.result:
            log.warning("아직 객체를 찾지 못해 %s 이동을 할 수 없음", direction)
            return
        picture, moved = self.views[1].picture, 0
        while moved < count:
            # gaze 표시가 없는 사진은 사진 가운데에서 시작한다.
            current, point = self.pointed or (None, (picture.width() // 2, picture.height() // 2))
            found = next_object(self.result["objects"], current, point, direction)
            if not found:
                break
            self.pointed, moved = found, moved + 1
        parts = []
        if moved:
            times = f" {moved}번" if count > 1 else ""
            parts.append(f"{direction}{'으로' if direction.endswith('쪽') else '로'}{times} 이동")
        if moved < count:
            parts.append(f"{direction}에 {'더 이상' if moved else '다른'} 객체가 없습니다")
        self.show_pointed(parts)

    def select_number(self, number):
        """위 사진의 번호로 객체를 고른다."""
        if not self.result:
            log.warning("아직 객체를 찾지 못해 %d번을 선택할 수 없음", number)
            return
        objects = self.result["objects"]
        if number > len(objects):
            self.show_pointed([f"{number}번 객체가 없습니다 (1~{len(objects)}번)" if objects else "찾은 객체가 없습니다"])
            return
        self.pointed = number - 1, middle(objects[number - 1], self.pointed and self.pointed[1])
        self.show_pointed([f"{number}번 선택"])

    def show_pointed(self, notes):
        """아래 사진과 설명 글을 지금 가리키는 객체로 바꾼다."""
        self.views[1].show_picture(draw_near(self.picture, self.result, self.pointed))
        parts = ([self.name(self.pointed[0])] if self.pointed else []) + notes
        self.captions[1].setText("  ·  ".join(["가리키는 객체"] + parts))
        log.info("포인트: %s", ", ".join(parts))

    def name(self, index):
        return f"{index + 1} {self.result['objects'][index]['name']}"

    def start(self, picture):
        self.working = picture
        log.info("사진 계산 시작: %s/%s", picture.parent.name, picture.name)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.finished.connect(self.done)
        self.process.errorOccurred.connect(self.not_started)
        self.process.start(str(SOURCE / "run.sh"), [str(picture)])

    def not_started(self, error):
        if error == QProcess.FailedToStart:
            self.finish("run.sh 를 실행하지 못함")

    def done(self, code, _status):
        output = bytes(self.process.readAll()).decode(errors="replace").strip()
        if code or not result_path(self.working).exists():
            self.finish(output.splitlines()[-1] if output else f"종료 코드 {code}")
        else:
            log.info("사진 계산 끝: %s", output.splitlines()[0])
            self.finish()

    def finish(self, error=None):
        """계산이 끝났다. 그 사이 다른 사진으로 넘겼으면 그 사진을 이어서 계산한다."""
        self.process, worked = None, self.working
        if error:
            log.error("사진 계산 실패: %s", error)
        if self.picture == worked:
            if error:
                self.show_text("객체를 찾지 못했습니다. 로그를 확인해 주세요")
            else:
                self.show_result()
        elif self.picture and not has_result(self.picture):
            self.start(self.picture)

    def close_process(self):
        """프로그램을 끌 때 부른다. run.sh 가 켠 컨테이너를 끄고 끝낼 시간을 준다."""
        self.timer.stop()
        if self.process:
            self.process.blockSignals(True)
            self.process.terminate()
            self.process.waitForFinished(5000)
