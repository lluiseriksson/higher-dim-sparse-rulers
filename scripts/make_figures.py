"""
Generate publication-grade vector figures (PDF + 300-DPI PNG) for the paper:
  1. paper/fig1_2d_density.pdf (.png): 2D optimal near-minimizer density f*(x, y) on [0, 1]^2
     from zero-float certified cert_2d_bicubic_m128.json, highlighting the two corner atoms
     at (0,0) and (0,1), the D-shaped zero-density void near (0, 1/2), and cross-section slices.
  2. paper/fig2_dim_scaling.pdf (.png): High-dimensional scaling law alpha_d = c_d / 2^(d/2)
     and per-axis constant c_d^(1/d) -> sqrt(2) across d = 1..12, contrasting certified enclosures,
     the face-corner ceiling sqrt(2), the marginal floor c_1/sqrt(2), the Leech-Fourier barrier,
     and exponential non-tensorizability against 1D and 2D tensor products.
"""
import json
import math
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "paper"
OUT.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "legend.fontsize": 8.5,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "figure.dpi": 300,
})


def make_fig1():
    data = json.loads((ROOT / "certificates" / "cert_2d_bicubic_m128.json").read_text(encoding="utf-8"))
    m = data["m"]
    scale = data["scale"]
    c = data["c_num"] / data["c_den"]
    U = np.array(data["U_int"], dtype=np.float64) / scale  # shape (m+1, m+1), rows=x, cols=y

    xs = np.linspace(0.0, 1.0, m + 1)
    ys = np.linspace(0.0, 1.0, m + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.3), gridspec_kw={"width_ratios": [1.18, 1.0]})

    # Left panel: 2D heatmap (x horizontal, y vertical -> transpose U!)
    im = ax1.imshow(
        U.T,
        origin="lower",
        extent=[0.0, 1.0, 0.0, 1.0],
        cmap="viridis",
        aspect="equal",
        vmin=0.0,
        vmax=np.max(U),
    )
    # Zero-density void contour
    ax1.contour(xs, ys, U.T, levels=[0.01], colors=["#ff4d4d"], linewidths=1.8, linestyles="--")
    cs = ax1.contour(xs, ys, U.T, levels=[0.5, 1.0, 1.5, 2.0, 2.5], colors="white", linewidths=0.7, alpha=0.75)
    ax1.clabel(cs, fmt="%.1f", fontsize=7.5, inline=True, manual=[(0.26, 0.72), (0.37, 0.72), (0.50, 0.70), (0.67, 0.65), (0.87, 0.50)])

    # Mark the two corner Dirac atoms at (0,0) and (0,1)
    ax1.scatter([0.0, 0.0], [0.0, 1.0], s=140, color="#ff3b30", edgecolor="white", linewidth=1.5, zorder=6, clip_on=False)
    bbox_lbl = dict(boxstyle="round,pad=0.22", facecolor="#1a1a2e", edgecolor="white", alpha=0.82, lw=0.7)
    ax1.annotate(r"$\frac{368}{1000}\delta_{(0,0)}$", xy=(0.02, 0.015), xytext=(0.24, 0.08),
                 color="white", fontweight="bold", fontsize=8.5, bbox=bbox_lbl,
                 arrowprops=dict(arrowstyle="->", color="white", lw=1.1))
    ax1.annotate(r"$\frac{368}{1000}\delta_{(0,1)}$", xy=(0.02, 0.985), xytext=(0.24, 0.90),
                 color="white", fontweight="bold", fontsize=8.5, bbox=bbox_lbl,
                 arrowprops=dict(arrowstyle="->", color="white", lw=1.1))
    ax1.text(0.105, 0.50, "D-shaped\nvoid\n($f=0$)", color="#ffdddd", fontsize=8.2,
             fontweight="bold", ha="center", va="center")

    cb = fig.colorbar(im, ax=ax1, fraction=0.046, pad=0.04)
    cb.set_label(r"Bulk density $f(x, y)$")
    ax1.set_xlabel(r"$x$")
    ax1.set_ylabel(r"$y$")
    ax1.set_title(r"2D Bicubic Witness ($m=128$, $c_2 < 2.352355$)")

    # Right panel: cross-sectional profiles f(x, y0) and f(x0, y)
    for y0, col, ls in [(0.0, "#1f77b4", "-"), (0.125, "#2ca02c", "-."), (0.25, "#ff7f0e", "--"), (0.50, "#d62728", "-")]:
        j = int(round(y0 * m))
        ax2.plot(xs, U[:, j], color=col, linestyle=ls, linewidth=1.8, label=rf"$y = {y0:g}$")
    ax2.axhline(1.0 / c, color="gray", linestyle=":", linewidth=1.2, label=rf"Plateau $1/c \approx {1/c:.3f}$")
    ax2.set_xlim(0, 1)
    ax2.set_ylim(-0.08, 2.95)
    ax2.set_xlabel(r"$x$")
    ax2.set_ylabel(r"Density $f(x, y)$")
    ax2.set_title(r"Horizontal Slices (Spontaneous $D_4 \to \mathbb{Z}_2$ Symmetry Breaking)")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="lower right", frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT / "fig1_2d_density.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig1_2d_density.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig1_2d_density.pdf / .png")


def make_fig2():
    c1_lb = 1.5602939647
    c1_ub = 1.5610178217
    K0 = 2.4344672564
    c2_ub = 2.3523544921
    c3_ub = 3.6707159542
    c4_ub = 5.4571234398  # pure 4D quadcubic m=8 (beats c_2^2 = 5.5336 and 4*sqrt(2) = 5.6569!)

    ds = np.arange(1, 13)
    sqrt2 = math.sqrt(2.0)

    # Panel A: Normalized constant alpha_d = c_d / 2^(d/2)
    alpha_lb = np.full_like(ds, c1_lb / sqrt2, dtype=float)
    alpha_leech = np.full_like(ds, math.sqrt(K0 / 2.0), dtype=float)
    alpha_face_ub = np.full_like(ds, sqrt2, dtype=float)

    # Best certified upper bounds for alpha_d
    alpha_best_ub = np.array([
        c1_ub / (2 ** 0.5),             # d=1
        c2_ub / 2.0,                    # d=2 (bicubic m=128)
        c3_ub / (2 ** 1.5),             # d=3 (tricubic m=16)
        c4_ub / 4.0,                    # d=4 (pure 4D quadcubic m=8: < 1.3643 < c_2^2/4 < sqrt(2))
        sqrt2, sqrt2, sqrt2, sqrt2, sqrt2, sqrt2, sqrt2, sqrt2,  # d>=5 (face-corner universal ceiling!)
    ])
    # 1D tensor-product growth: c_1^d / 2^(d/2) = (c_1 / sqrt(2))^d
    alpha_prod1d = (c1_lb / sqrt2) ** ds
    # 2D tensor-product growth (for even d): (c_2 / 2)^(d/2)
    ds_even = np.array([2, 4, 6, 8, 10, 12])
    alpha_prod2d = (c2_ub / 2.0) ** (ds_even / 2.0)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.3))

    # Left: alpha_d = c_d / 2^(d/2)
    ax1.fill_between(ds, alpha_lb, alpha_best_ub, color="#1f77b4", alpha=0.18, label=r"Certified enclosure for $\alpha_d = c_d / 2^{d/2}$")
    ax1.plot(ds, alpha_face_ub, "k--", lw=1.4, label=r"Face-corner ceiling $\sqrt{2} \approx 1.4142$")
    ax1.plot(ds, alpha_best_ub, "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"Certified upper bound on $\alpha_d$")
    ax1.plot(ds, alpha_lb, "s-", color="#2ca02c", lw=1.6, ms=4.2, label=r"Marginal projection floor $c_1/\sqrt{2} > 1.10329$")
    ax1.plot(ds, alpha_prod1d, "^:", color="#d62728", lw=1.7, ms=5.0, label=r"1D tensor product $(c_1/\sqrt{2})^d$ (diverges!)")
    ax1.plot(ds_even, alpha_prod2d, "D-.", color="#9467bd", lw=1.4, ms=4.5, label=r"2D tensor product $(c_2/2)^{d/2}$ (diverges!)")
    ax1.set_xlim(0.7, 12.3)
    ax1.set_ylim(1.02, 2.35)
    ax1.set_xticks(ds)
    ax1.set_xlabel(r"Dimension $d$")
    ax1.set_ylabel(r"Normalized constant $\alpha_d = c_d / 2^{d/2}$")
    ax1.set_title(r"Monotone Corridor $\alpha_d \uparrow \alpha_\infty \in [c_1/\sqrt{2}, \sqrt{2}]$")
    ax1.grid(True, alpha=0.28)
    ax1.legend(loc="upper left", fontsize=7.8, frameon=True, framealpha=0.92)

    # Right: per-axis scaling c_d^(1/d) -> sqrt(2)
    per_axis_ub = (alpha_best_ub * (2.0 ** (ds / 2.0))) ** (1.0 / ds)
    per_axis_lb = (alpha_lb * (2.0 ** (ds / 2.0))) ** (1.0 / ds)
    ax2.fill_between(ds, per_axis_lb, per_axis_ub, color="#1f77b4", alpha=0.18, label=r"Certified enclosure for $c_d^{1/d}$")
    ax2.plot(ds, per_axis_ub, "o-", color="#1f77b4", lw=2.0, ms=5.5, label=r"Upper bound on $c_d^{1/d}$")
    ax2.plot(ds, per_axis_lb, "s-", color="#2ca02c", lw=1.6, ms=4.2, label=r"Lower bound $(c_1/\sqrt{2})^{1/d}\sqrt{2}$")
    ax2.axhline(sqrt2, color="black", linestyle="--", lw=1.4, label=r"Exact limit $\lim_{d\to\infty} c_d^{1/d} = \sqrt{2}$")
    ax2.axhline(c1_lb, color="#d62728", linestyle=":", lw=1.5, label=r"1D baseline $c_1 > 1.56029$")
    ax2.annotate(r"$d=2$: $<1.5338$", xy=(2, per_axis_ub[1]), xytext=(2.18, 1.502),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax2.annotate(r"$d=3$: $<1.5426$", xy=(3, per_axis_ub[2]), xytext=(3.35, 1.551),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.9))
    ax2.annotate(r"$d=4$: $<1.5285$", xy=(4, per_axis_ub[3]), xytext=(4.55, 1.472),
                 fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.9))

    ax2.set_xlim(0.7, 12.3)
    ax2.set_ylim(1.40, 1.59)
    ax2.set_xticks(ds)
    ax2.set_xlabel(r"Dimension $d$")
    ax2.set_ylabel(r"Per-axis constant $c_d^{1/d}$")
    ax2.set_title(r"Exact Asymptotic Scaling $\lim_{d\to\infty} c_d^{1/d} = \sqrt{2}$")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper right", fontsize=7.8, frameon=True, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(OUT / "fig2_dim_scaling.pdf", bbox_inches="tight")
    fig.savefig(OUT / "fig2_dim_scaling.png", bbox_inches="tight")
    plt.close(fig)
    print("Generated fig2_dim_scaling.pdf / .png")


if __name__ == "__main__":
    make_fig1()
    make_fig2()
