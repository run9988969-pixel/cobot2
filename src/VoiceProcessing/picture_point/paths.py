"""폴더 위치와 사진 목록 (화면과 컨테이너 양쪽에서 사용)"""
import re
from datetime import datetime
from pathlib import Path

PICTURE_TYPES = (".jpg", ".jpeg", ".png")
# 바뀌면 결과를 다시 만들 파일
CALCULATION = ("method.py", "find_objects.py", "sam2_shapes.py", "shape.py", "names.py", "gaze_nearest.py")


def _source_dir():
    """picture_point 원본 폴더. 빌드해서 설치된 곳에서 실행해도 ~/ws/src 안의 원본을 찾는다."""
    here = Path(__file__).resolve().parent
    for parent in here.parents:
        folder = parent / "src" / "VoiceProcessing" / "picture_point"
        if (folder / "run.sh").exists():
            return folder
    return here


SOURCE = _source_dir()
MODEL_DIR = SOURCE.parent / "model"
PICTURE_DIR = SOURCE / "picture"
RESULT_DIR = SOURCE / "result"


def _folder_time(folder, now):
    """폴더 이름 12-28_1746 을 시각으로. 연도가 없으므로 지금보다 앞서면 작년으로 본다."""
    match = re.fullmatch(r"(\d\d)-(\d\d)_(\d\d)(\d\d)", folder.name)
    try:
        when = datetime(now.year, *map(int, match.groups()))
        return when if when <= now else when.replace(year=now.year - 1)
    except (AttributeError, ValueError):        # 이름 모양이 다르면 폴더가 바뀐 시각
        return datetime.fromtimestamp(folder.stat().st_mtime)


def _number(picture):
    """파일 이름 앞의 번호 (17_floor.jpg 는 17). 번호가 가장 큰 것이 마지막에 찍은 사진"""
    match = re.match(r"\d+", picture.name)
    return int(match.group()) if match else -1, picture.stat().st_mtime, picture.name


def all_pictures(root=PICTURE_DIR, now=None):
    """모든 사진을 찍은 순서대로 (오래된 폴더부터, 폴더 안에서는 번호 순서)"""
    now = now or datetime.now()
    folders = [f for f in root.iterdir() if f.is_dir()] if root.is_dir() else []
    return [picture for folder in sorted(folders, key=lambda f: (_folder_time(f, now), f.name))
            for picture in sorted((p for p in folder.iterdir() if p.suffix.lower() in PICTURE_TYPES),
                                  key=_number)]


def result_path(picture):
    """사진 하나의 결과 (객체 이름과 범위, gaze 위치)"""
    try:
        folder = RESULT_DIR / picture.relative_to(PICTURE_DIR).parent
    except ValueError:
        folder = RESULT_DIR
    return folder / f"{picture.stem}.json"


def has_result(picture):
    """이미 만든 결과를 그대로 써도 되는지. 사진이나 계산 코드가 더 나중에 바뀌었으면 다시 만든다."""
    try:
        sources = [picture] + [SOURCE / name for name in CALCULATION]
        return result_path(picture).stat().st_mtime >= max(path.stat().st_mtime for path in sources)
    except OSError:
        return False
