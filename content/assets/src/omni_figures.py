"""生成多模态第 4、5 章的数据图（SVG，浅色 / 深色各一份）。

只用 Python 标准库，不依赖 matplotlib。在仓库根目录运行：

    python3 content/assets/src/omni_figures.py

输出到 content/assets/，文件名带 -light / -dark 后缀，Markdown 里分别加
#only-light / #only-dark 引用，跟随 Material 的浅色 / 深色切换。

颜色取自 web/theme/stylesheets/extra.css 的 --mls-* 变量（底色、文字、线），
系列色用经过色盲区分度校验的四色：橙（thinker / GPU 0 上的 Stage）、
青（编码器）、黄（code2wav）、蓝（talker）。结构图（Stage 与进程）沿用
omni-seven-stages.png 的约定：accent 蓝 = Loop，灰 = 无模型，无底色 = 其他跑模型的 Stage，虚线框 = 进程。
"""

from pathlib import Path

OUT = Path(__file__).resolve().parent.parent

THEMES = {
    "light": dict(
        bg="#ffffff", text="#1c1b19", muted="#7a776f", faint="#b0aca2",
        line="#e6e3db", neutral="#d9d5cb",
        orange="#f47230", aqua="#00b894", yellow="#f2a600", blue="#257de0",
        accent="#2f5bea", accent_soft="#e3eaff", grey_fill="#ece9e1",
    ),
    "dark": dict(
        bg="#1e2024", text="#e7e5e0", muted="#a19e96", faint="#6c6a64",
        line="#2d2f35", neutral="#4a4c52",
        orange="#e76624", aqua="#00a888", yellow="#d28e05", blue="#338ced",
        accent="#7c9bff", accent_soft="#2b3143", grey_fill="#2d2f35",
    ),
}

MONO = '"SF Mono", Menlo, Consolas, "Roboto Mono", monospace'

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

    def text(self, x, y, s, size=13, color=None, anchor="start", weight=400, mono=False):
        color = color or self.c["text"]
        s = s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
        fam = f" font-family='{MONO}'" if mono else ""
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{color}" '
            f'text-anchor="{anchor}" font-weight="{weight}"{fam}>{s}</text>')

    def box(self, x, y, w, h, fill, stroke, width=1.2, rx=8, dash=None):
        d = f' stroke-dasharray="{dash}"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{width}"{d}/>')

    def arrow_v(self, x, y1, y2, color, both=False, head=7):
        """竖直箭头，从 y1 指向 y2；both=True 时两头都有箭头。"""
        sgn = 1 if y2 > y1 else -1
        a = y1 + (sgn * head if both else 0)
        self.line(x, a, x, y2 - sgn * head, color, 1.5)
        for tip, d in ((y2, sgn),) + (((y1, -sgn),) if both else ()):
            self.items.append(
                f'<path d="M{x - head * 0.6:.1f},{tip - d * head:.1f} L{x:.1f},{tip:.1f} '
                f'L{x + head * 0.6:.1f},{tip - d * head:.1f} Z" fill="{color}"/>')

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


# ---------------------------------------------------------------- 6. Stage 与进程
def fig_stage_process(c):
    W, H = 720, 500
    s = Svg(W, H, c)
    m, gap = 12, 24
    cw = (W - 2 * m - 2 * gap) / 3
    cols = [m + i * (cw + gap) for i in range(3)]
    P = 84                                   # 图主体的顶边
    stage_y = [P + 26, P + 140, P + 254]     # 左、中两栏 Stage 框的顶边，彼此对齐
    SH = 36

    def stage(x, y, w, name, kind):
        fill, stroke = dict(
            loop=(c["accent_soft"], c["accent"]),
            cpu=(c["grey_fill"], c["faint"]),
            once=(c["bg"], c["text"]),
        )[kind]
        s.box(x, y, w, SH, fill, stroke, 1.4)
        s.text(x + w / 2, y + 23, name, 14, anchor="middle", weight=600, mono=True)

    def process(x, y, w, h, label):
        s.box(x, y, w, h, "none", c["muted"], 1.3, rx=10, dash="5 4")
        s.text(x + 10, y + 17, label, 12, c["muted"])

    def edge(x, y1, y2, label, both=False):
        s.arrow_v(x, y1, y2, c["muted"], both)
        s.text(x + 10, (y1 + y2) / 2 + 5, label, 12.5, c["text"])

    heads = [("一个 Stage 一个进程", "Qwen3-Omni 语音模式（默认）"),
             ("多个 Stage 一个进程", "Qwen3-Omni 纯文本模式"),
             ("一个 Stage 多个进程", "thinker 做张量并行（TP）")]
    feet = [("CPU 工作互不拖慢", "消息要序列化或走共享内存"),
            ("没有序列化和 IPC", "抢 GIL；一个崩溃全部退出"),
            ("模型放得下、跑得快", "每层 All-Reduce，步调一致")]
    for x, (t, e), (good, bad) in zip(cols, heads, feet):
        s.text(x + cw / 2, 30, t, 15, anchor="middle", weight=600)
        s.text(x + cw / 2, 52, e, 12.5, c["muted"], "middle")
        s.text(x + 4, P + 330, "好处", 12.5, c["muted"], weight=600)
        s.text(x + 36, P + 330, good, 12.5)
        s.text(x + 4, P + 352, "代价", 12.5, c["muted"], weight=600)
        s.text(x + 36, P + 352, bad, 12.5)
    for x in cols[1:]:
        s.line(x - gap / 2, 16, x - gap / 2, P + 360, c["line"])

    # 左：三个进程，各包一个 Stage
    x = cols[0]
    for i, (name, kind) in enumerate((("thinker", "loop"), ("talker_ar", "loop"),
                                      ("code2wav", "once"))):
        y = stage_y[i] - 26
        process(x + 8, y, cw - 16, 72, "进程")
        stage(x + 24, stage_y[i], cw - 48, name, kind)
        if i < 2:
            edge(x + cw / 2 - 40, y + 75, stage_y[i + 1] - 29, "消息（跨进程）")

    # 中：一个进程包三个 Stage
    x = cols[1]
    process(x + 8, P, cw - 16, 300, "一个进程")
    for i, (name, kind) in enumerate((("preprocessing", "cpu"), ("thinker", "loop"),
                                      ("decode", "cpu"))):
        stage(x + 24, stage_y[i], cw - 48, name, kind)
        if i < 2:
            edge(x + cw / 2 - 40, stage_y[i] + SH + 3, stage_y[i + 1] - 3, "函数调用")

    # 右：一个 Stage 跨两个进程
    x = cols[2]
    edge(x + cw / 2, P, P + 32, "上游：一条消息")
    s.box(x + 8, P + 36, cw - 16, 212, c["accent_soft"], c["accent"], 1.4)
    s.text(x + 22, P + 60, "thinker", 14, weight=600, mono=True)
    s.text(x + cw - 22, P + 60, "一个 Stage", 12, c["muted"], "end")
    for k, y in enumerate((P + 74, P + 174)):
        s.box(x + 20, y, cw - 40, 60, c["bg"], c["muted"], 1.3, rx=10, dash="5 4")
        s.text(x + cw / 2, y + 25, f"进程 {k} · GPU {k}", 13, anchor="middle")
        s.text(x + cw / 2, y + 45, "一半权重", 12, c["muted"], "middle")
    s.arrow_v(x + cw / 2 - 40, P + 137, P + 171, c["muted"], both=True)
    s.text(x + cw / 2 - 28, P + 159, "每层 All-Reduce", 12.5)
    edge(x + cw / 2, P + 252, P + 292, "下游：一份结果")

    # 图例
    ly = H - 26
    s.line(m, ly - 28, W - m, ly - 28, c["line"])
    s.text(m + 4, ly, "实线框是 Stage：", 12, c["muted"])
    lx = m + 4 + 98
    for label, fill, stroke, dash in (
            ("Loop", c["accent_soft"], c["accent"], None),
            ("无模型、只用 CPU", c["grey_fill"], c["faint"], None),
            ("其他跑模型的 Stage", c["bg"], c["text"], None),
            ("虚线框是进程", "none", c["muted"], "5 4")):
        if dash:
            lx += 20
        s.box(lx, ly - 12, 22, 14, fill, stroke, 1.3, rx=3, dash=dash)
        s.text(lx + 28, ly, label, 12, c["muted"])
        lx += 28 + sum(12 if ord(ch) > 0x2e80 else 7 for ch in label) + 22
    return s


if __name__ == "__main__":
    save("omni-gpu-memory", fig_memory)
    save("omni-talker-colocation", fig_talker_timeline)
    save("omni-code2wav-windows", fig_c2w_windows)
    save("omni-code2wav-decode-count", fig_c2w_decode_count)
    save("omni-full-duplex", fig_duplex)
    save("omni-stage-process-layouts", fig_stage_process)
    print("written to", OUT)
