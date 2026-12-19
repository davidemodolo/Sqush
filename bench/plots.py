#!/usr/bin/env python3
"""Render the README images in docs/img/ (light and dark variants).

The numbers are the measurements of the default server (vision + MTP, 262k context) on an
RTX 3090, 600-token code answer; update DATA after a new run and re-run this script:

    python3 bench/plots.py            # needs matplotlib
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "img")

# Generation speed (tok/s) by prompt length.
DECODE = [
    # prompt, KV stage, with MTP (default server), without MTP
    ("2k", "f16", 178, 120),
    ("100k", "q8_0", 119, 68),
    ("187k", "q4_0", 47, 47),
]
# VRAM at the peak (q4_0 stage, 187k prompt, MTP suspended), MiB.
VRAM_TOTAL = 24576
VRAM = [
    ("Weights", 19222),
    ("KV cache + state", 2048),
    ("Compute", 1072),
    ("Vision", 706),
    ("CUDA runtime", 676),
]

THEMES = {
    "light": dict(bg="#ffffff", fg="#191919", fg2="#666666", grid="#e4e4e4",
                  s1="#257de0", s2="#f47230", s3="#00b894", s4="#f2a600", s5="#ee7fac",
                  free="#efefef", tile="#f5f7fa"),
    "dark": dict(bg="#0d1117", fg="#efefef", fg2="#9c9c9c", grid="#30363d",
                 s1="#338ced", s2="#e76624", s3="#00a888", s4="#d28e05", s5="#e24d8b",
                 free="#21262d", tile="#161b22"),
}

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "svg.fonttype": "path",
    "svg.hashsalt": "sqush",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def figure(t, w, h):
    fig = plt.figure(figsize=(w, h), dpi=100)
    fig.patch.set_facecolor(t["bg"])
    return fig


def style_axes(ax, t):
    ax.set_facecolor(t["bg"])
    for s in ("left", "bottom"):
        ax.spines[s].set_color(t["grid"])
    ax.tick_params(colors=t["fg2"], length=0)


def save(fig, name, mode):
    path = os.path.join(OUT, f"{name}-{mode}.svg")
    fig.savefig(path, facecolor=fig.get_facecolor(), metadata={"Date": None})
    if os.environ.get("PLOTS_PNG"):
        fig.savefig(os.path.join(os.environ["PLOTS_PNG"], f"{name}-{mode}.png"),
                    facecolor=fig.get_facecolor())
    plt.close(fig)
    print(path)


def hero(t, mode):
    fig = figure(t, 10, 3.2)
    fig.text(0.04, 0.80, "Sqush", fontsize=34, fontweight="bold", color=t["fg"], va="center")
    fig.text(0.04, 0.62, "Qwen4-35B-A3B on one 24 GB GPU, as an OpenAI-compatible API",
             fontsize=13, color=t["fg2"], va="center")
    tiles = [
        ("262k", "full context"),
        ("178 tok/s", "generation with MTP"),
        ("23.2 GB", "peak VRAM, RTX 3090"),
        ("vision", "image input"),
    ]
    x0, w, gap, y, h = 0.04, 0.215, 0.015, 0.10, 0.36
    for i, (big, small) in enumerate(tiles):
        x = x0 + i * (w + gap)
        fig.patches.append(matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=0.02", transform=fig.transFigure,
            facecolor=t["tile"], edgecolor=t["grid"], linewidth=1))
        fig.text(x + 0.02, y + h * 0.62, big, fontsize=22, fontweight="bold", color=t["fg"],
                 va="center")
        fig.text(x + 0.02, y + h * 0.25, small, fontsize=11, color=t["fg2"], va="center")
    save(fig, "hero", mode)


def decode(t, mode):
    fig = figure(t, 10, 4.2)
    ax = fig.add_axes([0.08, 0.2, 0.9, 0.62])
    style_axes(ax, t)
    n = len(DECODE)
    bw = 0.36
    xs = range(n)
    for i, (_, _, mtp, base) in enumerate(DECODE):
        for off, val, col in ((-bw / 2 - 0.01, mtp, t["s1"]), (bw / 2 + 0.01, base, t["s2"])):
            ax.bar(i + off, val, bw, color=col, edgecolor=t["bg"], linewidth=2)
            ax.text(i + off, val + 3, f"{val}", ha="center", va="bottom", fontsize=12,
                    color=t["fg"])
    ax.set_xticks(list(xs))
    labels = [f"{p} prompt\nKV {s}" + (", MTP suspended" if s == "q4_0" else "")
              for p, s, _, _ in DECODE]
    ax.set_xticklabels(labels, fontsize=11, color=t["fg2"])
    ax.set_ylim(0, 200)
    ax.set_yticks([0, 50, 100, 150, 200])
    ax.yaxis.grid(True, color=t["grid"], linewidth=0.8)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    fig.text(0.08, 0.93, "Generation speed (tok/s), 600-token answer, RTX 3090",
             fontsize=14, fontweight="bold", color=t["fg"], va="center")
    lx = 0.08
    for label, col in (("Sqush default (MTP)", t["s1"]), ("without MTP", t["s2"])):
        fig.patches.append(matplotlib.patches.Rectangle(
            (lx, 0.855), 0.013, 0.03, transform=fig.transFigure, color=col))
        fig.text(lx + 0.02, 0.87, label, fontsize=11, color=t["fg2"], va="center")
        lx += 0.25
    save(fig, "decode", mode)


def vram(t, mode):
    fig = figure(t, 10, 2.6)
    ax = fig.add_axes([0.03, 0.30, 0.94, 0.28])
    ax.set_facecolor(t["bg"])
    ax.axis("off")
    cols = [t["s1"], t["s2"], t["s3"], t["s4"], t["s5"]]
    left = 0
    for (label, mib), col in zip(VRAM, cols):
        ax.barh(0, mib, left=left, color=col, edgecolor=t["bg"], linewidth=2, height=1)
        left += mib
    ax.barh(0, VRAM_TOTAL - left, left=left, color=t["free"], edgecolor=t["bg"], linewidth=2,
            height=1)
    ax.set_xlim(0, VRAM_TOTAL)
    ax.set_ylim(-0.5, 0.5)
    ax.text(VRAM_TOTAL * 0.01, 0, f"Weights {VRAM[0][1] / 1024:.1f} GB", va="center",
            fontsize=12, color="#ffffff", fontweight="bold")
    fig.text(0.03, 0.85, "VRAM at the peak: 262k context, image input, 24 GB card",
             fontsize=14, fontweight="bold", color=t["fg"], va="center")
    lx = 0.03
    for (label, mib), col in list(zip(VRAM, cols)) + [(("free", VRAM_TOTAL - left), t["free"])]:
        fig.patches.append(matplotlib.patches.Rectangle(
            (lx, 0.10), 0.013, 0.07, transform=fig.transFigure, color=col,
            ec=t["grid"], lw=0.5))
        txt = f"{label} {mib / 1024:.1f} GB" if mib < 10000 else f"{label}"
        tx = fig.text(lx + 0.02, 0.135, txt, fontsize=10.5, color=t["fg2"], va="center")
        bb = tx.get_window_extent(fig.canvas.get_renderer()).transformed(fig.transFigure.inverted())
        lx = bb.x1 + 0.025
    save(fig, "vram", mode)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    for mode, t in THEMES.items():
        hero(t, mode)
        decode(t, mode)
        vram(t, mode)
