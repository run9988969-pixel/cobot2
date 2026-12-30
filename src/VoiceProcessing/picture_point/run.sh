#!/usr/bin/env bash
# 사진마다 객체의 이름과 범위를 찾아 result/ 에 저장한다.
# 음성 프로그램이 최신 사진으로 자동 실행하므로, 직접 쓸 일은 여러 장을 한꺼번에 만들 때뿐이다.
#
#   ./run.sh                  picture/ 안의 사진 전체
#   ./run.sh 사진.jpg         사진 한 장 (폴더도 가능)
#
# method.py 가 "sam2" 면 eye-tracking 의 파이썬으로(그래픽 카드 사용), "yolo" 면 이전처럼
# 도커 컨테이너 yolo-detection 안에서 계산한다.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BOX=yolo-detection
WORK=/picture_point
SOURCE="$(realpath "${1:-$HERE/picture}")"
[ -e "$SOURCE" ] || { echo "사진이 없습니다: $SOURCE"; exit 1; }

exec 9> "${TMPDIR:-/tmp}/picture_point_$(id -u).lock"
flock 9                                 # 두 번 동시에 실행되면 차례를 기다린다

# picture/ 안의 사진이면 날짜 폴더를 결과에도 그대로 둔다
case "$SOURCE" in
    "$HERE"/picture/*) SUB="${SOURCE#"$HERE"/picture/}" ;;
    *) SUB="$(basename "$SOURCE")" ;;
esac
[ "$SOURCE" = "$HERE/picture" ] && SUB=. || true

if grep -q '^FINDER = "sam2"' "$HERE/method.py"; then
    PYTHON="$HERE/../eye-tracking/eye_tracking/.venv/bin/python"
    [ -x "$PYTHON" ] || { echo "사진 준비물이 없습니다. VoiceProcessing 폴더에서 ./install.sh --vision 을 실행하세요"; exit 1; }
    INPUT="$(mktemp -d)"
    trap 'rm -rf "$INPUT"' EXIT
    trap 'exit 130' INT TERM
    mkdir -p "$INPUT/$(dirname "$SUB")" "$HERE/result"
    if [ -d "$SOURCE" ]; then
        mkdir -p "$INPUT/$SUB"
        cp -r "$SOURCE/." "$INPUT/$SUB/"
    else
        cp "$SOURCE" "$INPUT/$SUB"
    fi
    # lib/ 에는 이름 붙이기에 쓰는 clip 이 있다. 인터넷에는 접속하지 않는다
    PYTHONPATH="$HERE/..:$HERE/lib" PYTHONWARNINGS=ignore HF_HUB_OFFLINE=1 YOLO_OFFLINE=true YOLO_VERBOSE=false \
        "$PYTHON" -m picture_point.find_objects "$INPUT" "$HERE/result" 9>&- &
    JOB=$!
    trap 'kill $JOB 2> /dev/null; exit 130' INT TERM
    wait $JOB
else
    # 꺼져 있었으면 켜고, 끝나면 다시 끈다
    STARTED=
    finish() { [ -z "$STARTED" ] || docker stop -t 1 "$BOX" > /dev/null 9>&-; }
    trap finish EXIT
    trap 'exit 130' INT TERM
    if [ "$(docker inspect -f '{{.State.Running}}' "$BOX")" != true ]; then
        STARTED=1
        docker start "$BOX" > /dev/null
    fi

    docker exec "$BOX" sh -c "rm -rf $WORK/picture_point $WORK/input $WORK/result && mkdir -p $WORK/picture_point $WORK/model $WORK/result"
    for file in "$HERE"/*.py; do docker cp -q "$file" "$BOX:$WORK/picture_point/"; done
    for file in yoloe-11l-seg-pf.pt clip-vit-b-32.pt; do      # 모델은 크므로 바뀌었을 때만 복사
        size="$(docker exec "$BOX" stat -c %s "$WORK/model/$file" 2> /dev/null || true)"
        [ "$size" = "$(stat -c %s "$HERE/../model/$file")" ] || docker cp -q "$HERE/../model/$file" "$BOX:$WORK/model/"
    done
    if [ -d "$SOURCE" ]; then
        docker exec "$BOX" mkdir -p "$WORK/input/$SUB"
        docker cp -q "$SOURCE/." "$BOX:$WORK/input/$SUB/"
    else
        docker exec "$BOX" mkdir -p "$WORK/input/$(dirname "$SUB")"
        docker cp -q "$SOURCE" "$BOX:$WORK/input/$SUB"
    fi
    docker exec -w "$WORK" "$BOX" python3 -m picture_point.find_objects input result &
    wait $!
    mkdir -p "$HERE/result"
    docker cp -q "$BOX:$WORK/result/." "$HERE/result/"
fi

# 이름과 테두리를 그린 사진도 저장
PYTHONPATH="$HERE/.." QT_QPA_PLATFORM=offscreen python3 -m picture_point.draw
echo "결과: $HERE/result"
