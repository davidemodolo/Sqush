#!/usr/bin/env python3
"""Render the README images in docs/img/.

The numbers are the measurements of the default server (vision + MTP, 262k context) on an
RTX 3090, 600-token code answer. Update the constants after a new run and re-run:

    python3 bench/plots.py            # needs matplotlib and the Lato font
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
import numpy as np  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "img")

CTX = 262144
PEAK_VRAM_GB = 23.2
# prompt, KV stage, tok/s with MTP (default server), tok/s without MTP
DECODE = [
    ("2k", "f16", 178, 120),
    ("100k", "q8_0", 119, 68),
    ("187k", "q4_0", 47, 47),
]
# Cache size where the KV cache converts to the next stage (262k context).
STAGES = [("f16", 0, 70_000), ("q8_0", 70_000, 135_000), ("q4_0", 135_000, CTX)]

THEMES = {
    "light": dict(bg="#ffffff", fg="#1f2328", fg2="#59636e", line="#d1d9e0", track="#f0f3f6",
                  mtp="#1a7f37", mtp_fg="#ffffff", base="#b4bcc6", pill="#dafbe1",
                  ramp=["#d1f5d9", "#6fdd8b", "#1a7f37"], ramp_fg=["#0b3d1c", "#0b3d1c", "#ffffff"]),
    "dark": dict(bg="#0d1117", fg="#f0f6fc", fg2="#9198a1", line="#30363d", track="#161b22",
                 mtp="#3fb950", mtp_fg="#04260f", base="#3d444d", pill="#12361e",
                 ramp=["#aff5b4", "#3fb950", "#196c2e"], ramp_fg=["#0b3d1c", "#04260f", "#ffffff"]),
}

plt.rcParams.update({"font.family": "Lato", "svg.fonttype": "path", "svg.hashsalt": "sqush"})


def canvas(w, h, bg):
    """A figure where data units are pixels, origin bottom-left."""
    fig = plt.figure(figsize=(w / 100, h / 100), dpi=100)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, w)
    ax.set_ylim(0, h)
    ax.axis("off")
    if bg:
        fig.patch.set_facecolor(bg)
    return fig, ax


def rbox(ax, x, y, w, h, r, **kw):
    r = min(r, h / 2, w / 2)
    ax.add_patch(FancyBboxPatch((x + r, y + r), max(w - 2 * r, 0.01), max(h - 2 * r, 0.01),
                                boxstyle=f"round,pad={r}", linewidth=kw.pop("lw", 0), **kw))


def text_w(fig, ax, t):
    bb = t.get_window_extent(fig.canvas.get_renderer())
    return bb.width


def pill(fig, ax, x, y, label, bg, fg, size=13, h=30, pad=14, weight="bold"):
    t = ax.text(x + pad, y + h / 2, label, fontsize=size, color=fg, va="center",
                fontweight=weight)
    w = text_w(fig, ax, t) + 2 * pad
    rbox(ax, x, y, w, h, h / 2, facecolor=bg)
    return w


def save(fig, name):
    path = os.path.join(OUT, f"{name}.svg")
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={"Date": None})
    if os.environ.get("PLOTS_PNG"):
        fig.savefig(os.path.join(os.environ["PLOTS_PNG"], f"{name}.png"),
                    facecolor=fig.get_facecolor())
    plt.close(fig)
    print(os.path.normpath(path))


def hero():
    W, H = 1280, 440
    fig, ax = canvas(W, H, "#08120e")
    # Background: horizontal gradient plus a soft glow behind the stats card.
    gx = np.linspace(0, 1, 256)[None, :]
    c0, c1 = np.array([8, 18, 14]) / 255, np.array([10, 42, 30]) / 255
    ax.imshow(c0 + (c1 - c0) * gx[..., None], extent=(0, W, 0, H), aspect="auto", zorder=0)
    yy, xx = np.mgrid[0:H:4, 0:W:4]
    glow = np.exp(-(((xx - 1010) / 330) ** 2 + ((yy - 220) / 220) ** 2))
    rgba = np.zeros(glow.shape + (4,))
    rgba[..., :3] = np.array([63, 185, 80]) / 255
    rgba[..., 3] = glow * 0.28
    ax.imshow(rgba, extent=(0, W, 0, H), origin="lower", aspect="auto", zorder=1)

    ax.text(64, 300, "Sqush", fontsize=76, fontweight="black", color="#ffffff", va="center",
            zorder=3)
    ax.text(68, 212, "A 35B model with the full 262k context", fontsize=24, color="#e6f3ec",
            va="center", zorder=3)
    ax.text(68, 176, "on a single 24 GB GPU.", fontsize=24, color="#e6f3ec", va="center",
            zorder=3)
    x = 68
    for label in ("Qwen4-35B-A3B", "llama.cpp", "OpenAI API", "vision", "MTP"):
        x += pill(fig, ax, x, 92, label, "#ffffff1a", "#c8e6d3", size=13) + 10

    cx, cy, cw, ch = 840, 56, 380, 328
    rbox(ax, cx, cy, cw, ch, 22, facecolor="#ffffff12", edgecolor="#ffffff26", lw=1, zorder=2)
    rows = [("178", "tok/s", "generation, 2k prompt"),
            ("262k", "tokens", "context, image input"),
            (f"{PEAK_VRAM_GB}", "GB", "peak VRAM on an RTX 3090")]
    y = cy + ch - 56
    for big, unit, small in rows:
        t = ax.text(cx + 32, y, big, fontsize=40, fontweight="black", color="#ffffff",
                    va="center", zorder=3)
        ax.text(cx + 32 + text_w(fig, ax, t) + 10, y - 6, unit, fontsize=18,
                color="#7ee2a8", fontweight="bold", va="center", zorder=3)
        ax.text(cx + 34, y - 38, small, fontsize=14, color="#9fbfae", va="center", zorder=3)
        y -= 92
    # VRAM gauge under the last row.
    gx0, gw = cx + 34, cw - 68
    rbox(ax, gx0, cy + 14, gw, 8, 4, facecolor="#ffffff20", zorder=3)
    rbox(ax, gx0, cy + 14, gw * PEAK_VRAM_GB / 24, 8, 4, facecolor="#3fb950", zorder=4)
    save(fig, "hero")


def decode(mode):
    t = THEMES[mode]
    W, H = 1280, 520
    fig, ax = canvas(W, H, t["bg"])
    gain = max(m / b for _, _, m, b in DECODE)
    ax.text(48, H - 52, f"MTP makes generation up to {gain:.2f}x faster".replace(".00x", "x"),
            fontsize=28, fontweight="black", color=t["fg"], va="center")
    ax.text(48, H - 92, "Generation speed in tok/s, 600-token code answer, RTX 3090. "
            "At the last KV stage MTP is suspended to fit the full context.",
            fontsize=15, color=t["fg2"], va="center")
    lx = 48
    for label, col in (("Sqush (MTP)", t["mtp"]), ("without MTP", t["base"])):
        rbox(ax, lx, H - 136, 14, 14, 3, facecolor=col)
        tx = ax.text(lx + 22, H - 129, label, fontsize=14, color=t["fg2"], va="center")
        lx += 22 + text_w(fig, ax, tx) + 28

    x0, x1 = 230, 1060
    scale = (x1 - x0) / 190
    bh, gap, row = 30, 8, 108
    y = H - 210
    for prompt, stage, mtp, base in DECODE:
        ax.text(48, y + 4, f"{prompt} prompt", fontsize=20, fontweight="bold", color=t["fg"],
                va="center")
        ax.text(48, y - 24, f"KV cache {stage}", fontsize=14, color=t["fg2"], va="center")
        for val, col, yb in ((mtp, t["mtp"], y + gap / 2), (base, t["base"], y - bh - gap / 2)):
            rbox(ax, x0, yb, val * scale, bh, 6, facecolor=col)
            ax.text(x0 + val * scale + 10, yb + bh / 2, f"{val}", fontsize=16,
                    fontweight="bold", color=t["fg"], va="center")
        label = f"+{round((mtp / base - 1) * 100)}%" if mtp > base else "MTP off"
        pill(fig, ax, 1120, y - 15, label, t["pill"] if mtp > base else t["track"],
             t["fg"] if mtp > base else t["fg2"], size=15, h=32)
        y -= row
    save(fig, f"decode-{mode}")


def stages(mode):
    t = THEMES[mode]
    W, H = 1280, 330
    fig, ax = canvas(W, H, t["bg"])
    ax.text(48, H - 52, "One chat, the full 262k context", fontsize=28, fontweight="black",
            color=t["fg"], va="center")
    ax.text(48, H - 92, "The KV cache starts at full precision and is quantized as the chat "
            "grows; MTP runs until the last stage.", fontsize=15, color=t["fg2"], va="center")
    x0, x1 = 48, W - 48
    sx = (x1 - x0) / CTX
    y, h = 150, 56
    for i, (name, a, b) in enumerate(STAGES):
        rbox(ax, x0 + a * sx + (2 if i else 0), y, (b - a) * sx - (2 if i < 2 else 0), h, 8,
             facecolor=t["ramp"][i])
        ax.text(x0 + a * sx + 18, y + h / 2, f"KV {name}", fontsize=17, fontweight="bold",
                color=t["ramp_fg"][i], va="center")
    my, mh = 108, 28
    end = STAGES[1][2]
    rbox(ax, x0, my, end * sx, mh, 6, facecolor=t["mtp"])
    ax.text(x0 + 14, my + mh / 2, "MTP on", fontsize=14, fontweight="bold", color=t["mtp_fg"],
            va="center")
    rbox(ax, x0 + end * sx + 2, my, (CTX - end) * sx - 2, mh, 6, facecolor=t["track"],
         edgecolor=t["line"], lw=1)
    ax.text(x0 + end * sx + 16, my + mh / 2, "MTP suspended, back on in the next chat",
            fontsize=14, color=t["fg2"], va="center")
    for tok, label in ((0, "0"), (STAGES[1][1], "~70k"), (STAGES[2][1], "~135k"),
                       (CTX, "262k")):
        xx = x0 + tok * sx
        ha = "left" if tok == 0 else "right" if tok == CTX else "center"
        ax.add_patch(Rectangle((xx - 0.5, 84), 1, 16, color=t["line"]))
        ax.text(xx, 66, label, fontsize=14, color=t["fg2"], ha=ha, va="center")
    ax.text(x1, 32, "tokens in the chat", fontsize=13, color=t["fg2"], ha="right",
            va="center")
    save(fig, f"stages-{mode}")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    hero()
    for m in THEMES:
        decode(m)
        stages(m)
