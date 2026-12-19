"""Figures for the README, drawn from the data the 2D demo scripts save in examples/demo_2d/runs/.

    python examples/demo_2d/verify_against_stock.py --fd
    python examples/demo_2d/demo_2d.py --h 0.005
    python examples/demo_2d/demo_2d.py --optimize 10
    python docs/figures/make_readme_figures.py
"""

import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "..", "..", "examples", "demo_2d", "runs")
STOCK, OURS = "#5B3A8E", "#6CBF3E"     # deep purple / fluorescent green
INK, MUTED = "#222222", "#777777"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.linewidth": 0.7,
    "xtick.direction": "in", "ytick.direction": "in", "xtick.major.width": 0.7, "ytick.major.width": 0.7,
    "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 200, "legend.frameon": False,
})


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontsize=9, fontweight="bold", va="bottom", ha="left")


def design_image(ax, params, grid, title=None):
    n = int(round(np.sqrt(params.size)))
    ext = np.array([grid[0], grid[-1]]) * 1e6
    ax.imshow(params.reshape(n, n).T, origin="lower", cmap="Greys", vmin=0, vmax=1,
              extent=[*ext, *ext], interpolation="nearest")
    ax.set_xticks([])
    ax.set_yticks([])
    for side in ax.spines.values():
        side.set_visible(True)
        side.set_color(MUTED)
    if title:
        ax.set_title(title, fontsize=7, color=INK, pad=3)


def t_image(ax, T, wl, vmax, cbar=True):
    im = ax.imshow(T, aspect="auto", cmap="viridis", vmin=0, vmax=vmax, origin="upper",
                   extent=[wl[0] * 1e9, wl[-1] * 1e9, T.shape[0] + 0.5, 0.5], interpolation="nearest")
    ax.set_yticks(range(1, T.shape[0] + 1))
    ax.set_ylabel("output port")
    ax.set_xlabel("wavelength (nm)")
    if cbar:
        cb = plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
        cb.set_label("transmission", fontsize=7)
        cb.ax.tick_params(labelsize=6)
    return im


# --------------------------------------------------------------------------- Fig 1
def fig_pipeline(opt):
    T, P, grid, wl = opt["T"][-1], opt["params"][-1], opt["grid"], opt["wavelengths"]
    fig = plt.figure(figsize=(7.2, 2.9))
    s = 1.55 / 7.2                       # square node width in figure fraction
    h = s * 7.2 / 2.9
    y0 = 0.40
    ax_p = fig.add_axes([0.04, y0, s, h])
    design_image(ax_p, P, grid)
    ax_p.text(0.5, -0.06, "design $p$  (3,721 pixels)", transform=ax_p.transAxes, ha="center", va="top", fontsize=7)

    ax_t = fig.add_axes([0.385, y0 + 0.06, s, h - 0.12])
    t_image(ax_t, T, wl, vmax=T.max(), cbar=False)
    ax_t.set_xlabel("")
    ax_t.set_xticks([wl[0] * 1e9, wl[-1] * 1e9], [f"{wl[0] * 1e9:.0f}", f"{wl[-1] * 1e9:.0f} nm"])
    ax_t.text(0.5, -0.20, "transmission matrix $T$", transform=ax_t.transAxes, ha="center", va="top", fontsize=7)

    ax_l = fig.add_axes([0.72, y0, 0.26, h])
    ax_l.axis("off")
    ax_l.add_patch(FancyBboxPatch((0.02, 0.08), 0.96, 0.84, boxstyle="round,pad=0.02,rounding_size=0.06",
                                  fc="#F3EEF9", ec=STOCK, lw=0.8))
    ax_l.text(0.5, 0.74, "PyTorch loss  $L(T)$", ha="center", fontsize=8.5, fontweight="bold", color=INK)
    ax_l.text(0.5, 0.48, "any differentiable code:\nreconstruction decoder,\nneural network, physics model",
              ha="center", va="center", fontsize=6.8, color=INK, linespacing=1.4)
    ax_l.text(0.5, 0.17, "autograd  →  $\\partial L/\\partial T$", ha="center", fontsize=7.5, color=STOCK)

    over = fig.add_axes([0, 0, 1, 1])
    over.axis("off")
    over.set_xlim(0, 1)
    over.set_ylim(0, 1)

    def arrow(x0, y0_, x1, y1, color=INK, rad=0.0, lw=1.0):
        over.add_patch(FancyArrowPatch((x0, y0_), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=lw,
                                       color=color, connectionstyle=f"arc3,rad={rad}"))

    ym = y0 + h / 2
    arrow(0.04 + s + 0.01, ym, 0.385 - 0.06, ym)
    over.text((0.04 + s + 0.335) / 2, ym + 0.035, "1 forward\nFDTD run", ha="center", va="bottom", fontsize=7)
    arrow(0.385 + s + 0.012, ym, 0.72, ym)
    # return path
    arrow(0.85, y0 - 0.02, 0.04 + s / 2, y0 - 0.09, color=OURS, rad=-0.06, lw=1.4)
    over.text(0.47, 0.205, "$\\partial L/\\partial p = \\sum_{i,\\lambda}\\, \\partial L/\\partial T_{i\\lambda}\\;"
                          "\\cdot\\; \\partial T_{i\\lambda}/\\partial p$   (M adjoint FDTD runs, one per port)"
                          "   →   L-BFGS-B updates $p$",
              ha="center", fontsize=7, color=INK)
    over.text(0.85, y0 + h + 0.005, "decoder trained after each accepted step", ha="center", va="bottom",
              fontsize=6.5, color=MUTED)
    from matplotlib.transforms import Bbox
    w, hgt = fig.get_size_inches()
    fig.savefig(os.path.join(HERE, "pipeline.png"), bbox_inches=Bbox([[0, 0.15 * hgt], [w, hgt]]))
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 2
def fig_verification(equiv, fd_stock, fd_ours):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3))
    gs, go = equiv["g_stock"], equiv["g_adjointorch"]
    scale = np.abs(gs).max()
    lim = 1.05
    a.plot([-lim, lim], [-lim, lim], color=MUTED, lw=0.7, ls="--", zorder=1)
    a.scatter(gs / scale, go / scale, s=6, color=OURS, edgecolors="none", alpha=0.8, zorder=2,
              label="one design pixel")
    a.set_xlim(-lim, lim)
    a.set_ylim(-lim, lim)
    a.set_aspect("equal")
    a.set_xlabel("gradient, stock lumopt (normalised)")
    a.set_ylabel("gradient, adjointorch (normalised)")
    rel = np.linalg.norm(go - gs) / np.linalg.norm(gs)
    mant, expo = f"{rel:.1e}".split("e")
    a.text(0.04, 0.96, f"relative difference {mant}$\\times 10^{{{int(expo)}}}$\n{gs.size:,} components",
           transform=a.transAxes,
           va="top", fontsize=7)
    a.legend(loc="lower right", fontsize=7, markerscale=2.5, handletextpad=0.2)
    letter(a, "a")

    labels = ["gradient", "random 1", "random 2"]
    x = np.arange(3)
    for data, color, marker, name in [(fd_stock, STOCK, "o", "stock lumopt FOM"),
                                      (fd_ours, OURS, "^", "adjointorch, multi-port loss")]:
        ratio = [d["adjoint"] / d["fd"] for d in data]
        b.plot(x, ratio, color=color, marker=marker, ms=6, lw=1.2, label=name)
    b.axhline(1.0, color=MUTED, lw=0.7, ls="--", label="exact agreement")
    b.set_ylim(0.9, 1.45)
    b.set_xticks(x, labels)
    b.set_xlim(-0.4, 2.4)
    b.set_ylabel("adjoint / finite difference")
    b.set_xlabel("perturbation direction")
    b.set_box_aspect(1)
    b.legend(loc="upper left", fontsize=7)
    letter(b, "b")
    fig.tight_layout(w_pad=3)
    fig.savefig(os.path.join(HERE, "verification.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


# --------------------------------------------------------------------------- Fig 3
def fig_optimization(opt):
    loss, T, P, grid, wl = opt["loss"], opt["T"], opt["params"], opt["grid"], opt["wavelengths"]
    fig = plt.figure(figsize=(7.2, 3.7))
    gs = fig.add_gridspec(2, 4, wspace=0.75, hspace=0.35)
    a = fig.add_subplot(gs[:, :2])
    it = np.arange(len(loss))
    a.plot(it, loss, color=OURS, marker="^", ms=5, lw=1.2)
    a.set_yscale("log")
    a.set_xlabel("design iteration")
    a.set_ylabel("reconstruction loss")
    a.set_box_aspect(1)
    a.annotate("first decoder update\n(random initialisation)", xy=(0.5, np.sqrt(loss[0] * loss[1])),
               xytext=(2.2, 0.3), fontsize=7, color=INK,
               arrowprops=dict(arrowstyle="-|>", color=OURS, lw=0.9, shrinkA=2, shrinkB=3))
    a.text(0.96, 0.95, f"{loss[1] / loss[-1]:.1f}× from iteration 1 to {len(loss) - 1}", transform=a.transAxes,
           ha="right", va="top", fontsize=7)
    letter(a, "a", dx=-0.2)

    vmax = max(T[0].max(), T[-1].max())
    for k, (idx, name) in enumerate([(0, "initial"), (-1, "final")]):
        d = fig.add_subplot(gs[k, 2])
        design_image(d, P[idx], grid, title=f"{name} design")
        t = fig.add_subplot(gs[k, 3])
        t_image(t, T[idx], wl, vmax=vmax, cbar=(k == 0))
        t.set_box_aspect(1)
        t.set_title(f"{name} $T$", fontsize=7, pad=3)
        if k == 0:
            letter(d, "b", dx=-0.3)
            letter(t, "c", dx=-0.45)
            t.set_xlabel("")
    fig.savefig(os.path.join(HERE, "optimization.png"), bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    opt = np.load(os.path.join(RUNS, "optimize_neural.npz"))
    equiv = np.load(os.path.join(RUNS, "verify_against_stock.npz"))
    with open(os.path.join(RUNS, "gradcheck_stock_h0.005.json")) as f:
        fd_stock = json.load(f)
    with open(os.path.join(RUNS, "gradcheck_ridge_h0.005.json")) as f:
        fd_ours = json.load(f)
    fig_pipeline(opt)
    fig_verification(equiv, fd_stock, fd_ours)
    fig_optimization(opt)
    print("loss:", opt["loss"])
    print("relative gradient difference:",
          np.linalg.norm(equiv["g_adjointorch"] - equiv["g_stock"]) / np.linalg.norm(equiv["g_stock"]))
    for name, d in [("stock", fd_stock), ("adjointorch", fd_ours)]:
        print(name, [f"{r['label']}: {r['adjoint'] / r['fd']:.3f}" for r in d])
