"""엘리베이터 버튼 패널 A4 인쇄용 이미지 생성 (모든 치수 단위: mm, 원점: 용지 왼쪽 위)"""
from PIL import Image, ImageDraw, ImageFont

DPI = 300
S = DPI / 25.4
W, H = 210, 297
FONT = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
WALL, PANEL, EDGE = "#FFFFFF", "#C3C8CD", "#5E666E"
FACE, INK = "#FFFFFF", "#111111"
px = lambda v: round(v * S)


def base():
    im = Image.new("RGB", (px(W), px(H)), WALL)
    d = ImageDraw.Draw(im)
    d.rounded_rectangle([px(15), px(12), px(195), px(285)], px(8), PANEL, EDGE, px(1.2))
    for x in (24, 186):                      # 나사
        for y in (21, 276):
            d.ellipse([px(x-2.5), px(y-2.5), px(x+2.5), px(y+2.5)], "#98A0A8", EDGE, px(.4))
            d.line([px(x-1.5), px(y), px(x+1.5), px(y)], EDGE, px(.5))
    return im, d


def display(d, cx, cy, w, h, floor):
    """층 표시기: 검은 사각형 + 빨간 7세그먼트 (둥근 버튼과 구분됨)"""
    d.rounded_rectangle([px(cx-w/2), px(cy-h/2), px(cx+w/2), px(cy+h/2)], px(3), "#0B0B0B", EDGE, px(1.2))
    a, t = h * .33, h * .10                  # 세그먼트 길이, 두께
    seg = {"a": (0, -a, 1), "g": (0, 0, 1), "d": (0, a, 1),
           "b": (a/2, -a/2, 0), "c": (a/2, a/2, 0), "f": (-a/2, -a/2, 0), "e": (-a/2, a/2, 0)}
    on = {1: "bc", 2: "abged", 3: "abgcd"}[floor]
    off = -a/2 if floor == 1 else 0          # 숫자 1은 가운데로
    for s in on:
        x, y, hor = seg[s]
        x, y = cx + x + off, cy + y
        l, n = a/2 - t*.15, t/2
        dx, dy = (l, n) if hor else (n, l)
        d.rounded_rectangle([px(x-dx), px(y-dy), px(x+dx), px(y+dy)], px(t*.3), "#FF2A1F")


def button(d, cx, cy, r, ring):
    for rr, c in ((r, INK), (r-.8, ring), (r-4, INK), (r-4.6, FACE)):
        d.ellipse([px(cx-rr), px(cy-rr), px(cx+rr), px(cy+rr)], c)


def poly(d, cx, cy, pts):
    d.polygon([(px(cx+x), px(cy+y)) for x, y in pts], INK)


def number(d, cx, cy, text, size):
    f = ImageFont.truetype(FONT, px(size))
    l, t, r, b = d.textbbox((0, 0), text, font=f)
    d.text((px(cx) - (l+r)/2, px(cy) - (t+b)/2), text, INK, font=f)


def hall():
    im, d = base()
    display(d, 105, 65, 100, 60, 1)
    button(d, 105, 146, 30, "#1E9E4A"); poly(d, 105, 144, [(0, -15), (17, 14), (-17, 14)])
    button(d, 105, 227, 30, "#F07C00"); poly(d, 105, 229, [(0, 15), (17, -14), (-17, -14)])
    return im


def car():
    im, d = base()
    display(d, 105, 50, 80, 46, 1)
    for n, y in ((3, 102), (2, 152), (1, 202)):
        button(d, 105, y, 21, "#1F62D0"); number(d, 105, y, str(n), 31)
    for x, ring, kind in ((62, "#1E9E4A", "open"), (148, "#D3212C", "close")):
        y = 249
        button(d, x, y, 21, ring)
        d.rectangle([px(x-.9), px(y-9), px(x+.9), px(y+9)], INK)
        for s in (-1, 1):
            tip, back = (12.5, 3.5) if kind == "open" else (3.5, 12.5)
            poly(d, x, y, [(s*tip, 0), (s*back, -7.5), (s*back, 7.5)])
    return im


if __name__ == "__main__":
    pages = {"elevator_1_outside": hall(), "elevator_2_inside": car()}
    for name, im in pages.items():
        im.save(name + ".png", dpi=(DPI, DPI))
    a, b = pages.values()
    a.save("elevator_panels_A4.pdf", save_all=True, append_images=[b], resolution=DPI, quality=95)
    sheet = Image.new("RGB", (1260, 877), "#777777")
    for i, im in enumerate(pages.values()):
        sheet.paste(im.resize((610, 863)), (10 + i*630, 7))
    import sys
    if len(sys.argv) > 1:
        sheet.save(sys.argv[1])
