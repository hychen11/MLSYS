"""生成多模态第 4、5 章的数据图（SVG，浅色 / 深色各一份）。

只用 Python 标准库，不依赖 matplotlib。在仓库根目录运行：

    python3 content/assets/src/omni_figures.py

输出到 content/assets/，文件名带 -light / -dark 后缀，Markdown 里分别加
#only-light / #only-dark 引用，跟随 Material 的浅色 / 深色切换。

颜色取自 web/theme/stylesheets/extra.css 的 --mls-* 变量（底色、文字、线），
系列色用经过色盲区分度校验的四色：橙（thinker / GPU 0 上的 Stage）、
青（编码器）、黄（code2wav）、蓝（talker）。
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent

THEMES = {
    "light": dict(
        bg="#ffffff", text="#1c1b19", muted="#7a776f", faint="#b0aca2",
        line="#e6e3db", neutral="#d9d5cb",
        orange="#f47230", aqua="#00b894", yellow="#f2a600", blue="#257de0",
    ),
    "dark": dict(
        bg="#1e2024", text="#e7e5e0", muted="#a19e96", faint="#6c6a64",
        line="#2d2f35", neutral="#4a4c52",
        orange="#e76624", aqua="#00a888", yellow="#d28e05", blue="#338ced",
    ),
}

FONT = ('-apple-system, "PingFang SC", "Hiragino Sans GB", "Noto Sans SC", '
        '"Microsoft YaHei", "Inter", sans-serif')


class Svg:
    def __init__(self, w, h, c):
        self.w, self.h, self.c = w, h, c
        self.items = []

    def rect(self, x, y, w, h, fill, rx=3, extra=""):
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{max(w, 0):.1f}" height="{h:.1f}" '
            f'rx="{rx}" fill="{fill}" {extra}/>')

    def line(self, x1, y1, x2, y2, color, width=1, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" '
            f'stroke="{color}" stroke-width="{width}"{d}/>')

    def text(self, x, y, s, size=13, color=None, anchor="start", weight=400):
        color = color or self.c["text"]
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}">{s}</text>')

    def render(self):
        defs = (
            '<defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" '
            'patternTransform="rotate(45)">'
            f'<rect width="6" height="6" fill="{self.c["bg"]}"/>'
            f'<line x1="0" y1="0" x2="0" y2="6" stroke="{self.c["faint"]}" stroke-width="2"/>'
            '</pattern></defs>')
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.w} {self.h}" '
            f'width="{self.w}" height="{self.h}" font-family=\'{FONT}\'>'
            f'<rect width="{self.w}" height="{self.h}" fill="{self.c["bg"]}"/>'
            + defs + "".join(self.items) + "</svg>\n")


def save(name, build):
    for theme, c in THEMES.items():
        svg = build(c)
        (OUT / f"{name}-{theme}.svg").write_text(svg.render(), encoding="utf-8")


# ---------------------------------------------------------------- 1. 显存
# 参数量来自作者材料；BF16 每个参数 2 Bytes。
GB = dict(thinker=30.5 * 2, enc=(0.65 + 0.54) * 2, c2w=0.22 * 2, talker=3.3 * 2)


def fig_memory(c):
    s = Svg(760, 330, c)
    x0, x1, vmax = 190, 720, 90.0
    sx = lambda v: x0 + (x1 - x0) * v / vmax
    s.text(20, 28, "只算 BF16 权重（不含 KV Cache 和激活），单位 GB", 13, c["muted"])
    rows = [
        ("默认 · GPU 0", ["thinker", "enc", "c2w"], 70),
        ("默认 · GPU 1", ["talker"], 110),
        ("colocated · GPU 0", ["thinker", "enc", "c2w", "talker"], 175),
        ("colocated · GPU 1", [], 215),
    ]
    colors = dict(thinker=c["orange"], enc=c["aqua"], c2w=c["yellow"], talker=c["blue"])
    for x in range(0, 91, 10):
        s.line(sx(x), 50, sx(x), 240, c["line"])
        s.text(sx(x), 258, str(x), 11, c["muted"], "middle")
    s.line(x0 - 4, 152, x1, 152, c["line"])
    for label, parts, y in rows:
        s.text(x0 - 12, y + 20, label, 13, anchor="end")
        acc = 0.0
        for p in parts:
            w = sx(acc + GB[p]) - sx(acc)
            s.rect(sx(acc) + (1 if acc else 0), y, w - (2 if acc else 1), 28, colors[p], rx=3)
            acc += GB[p]
        if parts:
            s.text(sx(acc) + 8, y + 19, f"{acc:.1f}", 13, weight=600)
        else:
            s.text(x0 + 6, y + 19, "空闲", 13, c["muted"])
    cap = 85.9
    s.line(sx(cap), 50, sx(cap), 240, c["text"], 1.5, "4 3")
    s.text(sx(cap) - 4, 46, "80 GiB ≈ 86 GB", 11, c["muted"], "end")
    # 图例
    lx, ly = 20, 290
    items = [("thinker 61.0", "thinker"), ("两个编码器 2.4", "enc"),
             ("code2wav 0.44", "c2w"), ("talker + code predictor 6.6", "talker")]
    for name, key in items:
        s.rect(lx, ly - 11, 12, 12, colors[key], rx=2)
        s.text(lx + 18, ly, name, 12)
        lx += 18 + len(name) * 7.2 + 26
    s.text(20, 318, "卡的容量线按全书默认的 H100 80 GB 画，作者材料没有写卡型", 11, c["muted"])
    return s


# ---------------------------------------------------------------- 2. talker 同卡 vs 独占
def fig_talker_timeline(c):
    s = Svg(760, 330, c)
    x0, x1, tmax = 120, 730, 3.0
    sx = lambda t: x0 + (x1 - x0) * t / tmax
    steps, step = 12, 0.10

    def axis(y):
        for t in (0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0):
            s.line(sx(t), y, sx(t), y + 4, c["muted"])
            s.text(sx(t), y + 17, f"{t:g} s", 11, c["muted"], "middle")
        s.line(x0, y, x1, y, c["muted"])

    # 上：同卡
    s.text(20, 26, "talker 和 thinker 在同一张卡（GPU 0）", 13, weight=600)
    yA = 44
    s.text(x0 - 10, yA + 17, "GPU 0", 12, anchor="end")
    s.text(x0 - 10, yA + 49, "talker 请求", 12, anchor="end")
    t, wait = 0.0, (2.7 - steps * step) / steps
    for i in range(steps):
        s.rect(sx(t) + 1, yA, sx(t + wait) - sx(t) - 2, 26, c["orange"])
        s.rect(sx(t) + 1, yA + 32, sx(t + wait) - sx(t) - 2, 26, "url(#hatch)")
        t += wait
        s.rect(sx(t) + 1, yA, sx(t + step) - sx(t) - 2, 26, c["blue"])
        s.rect(sx(t) + 1, yA + 32, sx(t + step) - sx(t) - 2, 26, c["blue"])
        t += step
    s.line(sx(2.7), yA - 6, sx(2.7), yA + 64, c["text"], 1.5)
    s.text(sx(2.7) - 4, yA + 76, "2.7 s", 12, weight=600, anchor="end")
    axis(yA + 84)

    # 下：独占
    s.text(20, 178, "talker 独占 GPU 1", 13, weight=600)
    yB = 196
    s.text(x0 - 10, yB + 17, "GPU 0", 12, anchor="end")
    s.text(x0 - 10, yB + 49, "GPU 1 · talker", 12, anchor="end")
    t = 0.0
    while t < 2.95:
        s.rect(sx(t) + 1, yB, sx(min(t + 0.22, 3.0)) - sx(t) - 2, 26, c["orange"])
        t += 0.22
    gap = (1.4 - steps * step) / (steps - 1)
    t = 0.0
    for i in range(steps):
        s.rect(sx(t) + 1, yB + 32, sx(t + step) - sx(t) - 2, 26, c["blue"])
        t += step + gap
    s.line(sx(1.4), yB - 6, sx(1.4), yB + 64, c["text"], 1.5)
    s.text(sx(1.4) + 6, yB + 76, "1.4 s，早约 48%（原图标 46%）", 12, weight=600)
    axis(yB + 84)

    # 图例
    lx, ly = 120, 322
    for name, fill in (("GPU 0 上的 Stage 在跑", c["orange"]), ("talker 在跑", c["blue"]),
                       ("talker 排队等 GPU", "url(#hatch)")):
        s.rect(lx, ly - 11, 12, 12, fill, rx=2, extra=f'stroke="{c["faint"]}" stroke-width="0.5"')
        s.text(lx + 18, ly, name, 12)
        lx += 18 + len(name) * 12 + 20
    return s


# ---------------------------------------------------------------- 3. code2wav 窗口
CTX, CHUNK = 25, 10


def fig_c2w_windows(c):
    s = Svg(760, 330, c)
    x0, x1, fmax = 90, 600, 60
    sx = lambda f: x0 + (x1 - x0) * f / fmax
    s.text(20, 26, "横轴是帧（一帧 80 ms），每行是一次 code2wav 调用", 13, c["muted"])
    for f in range(0, 61, 10):
        s.line(sx(f), 44, sx(f), 270, c["line"])
        s.text(sx(f), 288, f"{f}", 11, c["muted"], "middle")
        s.text(sx(f), 302, f"{f * 0.08:.1f} s", 10, c["faint"], "middle")
    s.text(x1 + 14, 40, "解码帧数", 12, c["muted"])
    for k in range(6):
        y = 52 + k * 36
        new0 = k * CHUNK
        ctx0 = max(0, new0 - CTX)
        s.text(x0 - 12, y + 18, f"窗口 {k + 1}", 12, anchor="end")
        if new0 > ctx0:
            s.rect(sx(ctx0) + 1, y, sx(new0) - sx(ctx0) - 2, 24, "url(#hatch)",
                   extra=f'stroke="{c["faint"]}" stroke-width="1"')
        s.rect(sx(new0) + 1, y, sx(new0 + CHUNK) - sx(new0) - 2, 24, c["blue"])
        n = new0 - ctx0 + CHUNK
        s.text(x1 + 14, y + 17, f"{new0 - ctx0} + {CHUNK} = {n}", 12,
               weight=600 if n == CTX + CHUNK else 400)
    lx, ly = 90, 322
    for name, fill in (("左上下文（只为让卷积看到过去，输出丢弃）", "url(#hatch)"),
                       ("这次新发出的 10 帧", c["blue"])):
        s.rect(lx, ly - 11, 12, 12, fill, rx=2, extra=f'stroke="{c["faint"]}" stroke-width="1"')
        s.text(lx + 18, ly, name, 12)
        lx += 18 + len(name) * 12 + 10
    return s


def fig_c2w_decode_count(c):
    s = Svg(760, 345, c)
    ns = [1, 2, 5, 10, 20, 40]
    labels = [f"N = {n}" for n in ns] + ["不流式"]
    vals = [(CTX + n) / n for n in ns] + [1.0]
    waits = [f"{n * 80} ms" for n in ns] + ["整段"]
    x0, x1, y0, y1, vmax = 70, 740, 250, 50, 28
    sy = lambda v: y0 - (y0 - y1) * v / vmax
    for v in (0, 5, 10, 15, 20, 25):
        s.line(x0, sy(v), x1, sy(v), c["line"])
        s.text(x0 - 8, sy(v) + 4, str(v), 11, c["muted"], "end")
    s.text(20, 26, "每帧平均被 code2wav 解码几次：(25 + N) ÷ N，越低 GPU 活越少", 13, c["muted"])
    bw = (x1 - x0) / len(vals)
    for i, (lab, v, w) in enumerate(zip(labels, vals, waits)):
        cx = x0 + bw * (i + 0.5)
        fill = c["blue"] if lab == "N = 10" else c["neutral"]
        s.rect(cx - 22, sy(v), 44, y0 - sy(v), fill, rx=4)
        s.rect(cx - 22, y0 - 4, 44, 4, fill, rx=0)
        s.text(cx, sy(v) - 7, f"{v:g}", 13, weight=600 if lab == "N = 10" else 400, anchor="middle")
        s.text(cx, y0 + 20, lab, 12, anchor="middle")
        s.text(cx, y0 + 40, w, 11, c["muted"], "middle")
    s.line(x0, y0, x1, y0, c["muted"])
    s.text(x0 - 8, y0 + 40, "攒块", 11, c["muted"], "end")
    s.text(20, 330, "N = 每块新帧数；第二行是攒够一块要等的语音时长 N × 80 ms；蓝色是 SGLang-Omni 的取值", 11, c["muted"])
    return s


# ---------------------------------------------------------------- 4. 全双工
def fig_duplex(c):
    s = Svg(760, 360, c)
    x0, x1, tmax = 110, 740, 8.5
    sx = lambda t: x0 + (x1 - x0) * t / tmax
    user = [(0.0, 1.2, "is it cold…"), (2.2, 3.2, "…in Paris?"), (5.5, 6.1, "mm-hm")]

    def lanes(y, model, marks, title):
        s.text(20, y - 14, title, 13, weight=600)
        s.text(x0 - 10, y + 17, "用户", 12, anchor="end")
        s.text(x0 - 10, y + 49, "模型", 12, anchor="end")
        for a, b, lab in user:
            s.rect(sx(a) + 1, y, sx(b) - sx(a) - 2, 26, c["orange"])
            s.text((sx(a) + sx(b)) / 2, y + 17, lab, 11, "#ffffff", "middle", 600)
        for a, b, lab in model:
            s.rect(sx(a) + 1, y + 32, sx(b) - sx(a) - 2, 26, c["blue"])
            if lab:
                s.text((sx(a) + sx(b)) / 2, y + 49, lab, 11, "#ffffff", "middle", 600)
        for t, lab, below in marks:
            s.line(sx(t), y - 4, sx(t), y + 62, c["text"], 1.5, "4 3")
            s.text(sx(t) + 4, y + 76 if below else y - 2, lab, 11, c["text"])

    vad_model = [(2.0, 2.2, ""), (4.0, 5.5, "回答"), (6.9, 8.3, "重新开口")]
    vad_marks = [(2.2, "① 半句被抢答后打断", True), (5.5, "② 被 mm-hm 打断", True)]
    lanes(48, vad_model, vad_marks, "turn-based + VAD：静音满 800 ms 就开口，听到声音就停")
    for a in (1.2, 3.2, 6.1):
        s.rect(sx(a), 48 + 32, sx(a + 0.8) - sx(a), 26, "url(#hatch)", rx=0,
               extra=f'stroke="{c["faint"]}" stroke-width="1"')
    s.text(sx(1.2), 48 + 100, "斜线：每次开口前固定等 800 ms", 11, c["muted"])

    dup_model = [(4.0, 7.0, "回答（mm-hm 时不停）")]
    lanes(210, dup_model, [], "full duplex：模型边说边听，每秒决定一次 listen / speak")
    for t in range(0, 9):
        y = 210 + 66
        d = "S" if 4 <= t < 7 else "L"
        s.line(sx(t), y - 6, sx(t), y, c["muted"])
        s.text(sx(t), y + 13, d, 11, c["blue"] if d == "S" else c["muted"], "middle", 600)
    s.text(x0 - 10, 210 + 79, "决定", 12, anchor="end")
    for t in (0, 2, 4, 6, 8):
        s.text(sx(t), 330, f"{t} s", 11, c["muted"], "middle")
    s.line(x0, 316, x1, 316, c["muted"])
    s.text(20, 352, "示意：用户语句的长短和模型回答的位置是画出来的，只有 800 ms 规则和每秒一次的决定来自作者材料",
           11, c["muted"])
    return s


if __name__ == "__main__":
    save("omni-gpu-memory", fig_memory)
    save("omni-talker-colocation", fig_talker_timeline)
    save("omni-code2wav-windows", fig_c2w_windows)
    save("omni-code2wav-decode-count", fig_c2w_decode_count)
    save("omni-full-duplex", fig_duplex)
    print("written to", OUT)
