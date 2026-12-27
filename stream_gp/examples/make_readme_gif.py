"""Makes the animation of the README: StreamGP learning a function from a stream of points.

The points do not cover the input space evenly. They come from a cluster that
starts out broad, shrinks while its centre moves along a curved path, and then
stays in one region, as the points of an adaptive sampler do. The prediction
fills in where the points go, and stays uncertain elsewhere.

Four panels with the same axes:

  1. The target function, with the points seen so far in white and the newest
     ones in red.
  2. The prediction, on the colour scale of panel 1.
  3. The relative uncertainty, std / |prediction|, on a logarithmic scale from
     0.1% to 100%.
  4. The relative error, |prediction - truth| / |truth|, on the same scale.

A cyan contour on panels 2 to 4 encloses the region where the relative
uncertainty is below 1%.

    python make_readme_gif.py                # the animation of the README
    python make_readme_gif.py --quick        # a small, fast preview
    python make_readme_gif.py --final-only   # only the last frame, as a PNG

Output: docs/figures/stream_gp_local_learning.gif and ..._final.png.
"""

import argparse
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors
from PIL import Image

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from streamgp import StreamGP


# --------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------

parser = argparse.ArgumentParser()
parser.add_argument("--quick", action="store_true",
                    help="Small/fast preview render for iterating on the design.")
parser.add_argument("--final-only", action="store_true",
                    help="Run the full stream but render only the final frame "
                         "(saved as the PNG, no GIF) -- for previewing the end state.")
parser.add_argument("--seed", type=int, default=4)
args = parser.parse_args()

def TARGET(x):
    """The Himmelblau function on the unit square, shifted and scaled to lie between 10 and 80,
    away from zero: the errors and uncertainties shown are relative ones."""
    a, b = -5 + 10 * x[0], -5 + 10 * x[1]
    return 10.0 * (np.log((a ** 2 + b - 11) ** 2 + (a + b ** 2 - 7) ** 2 + 1) + 1.0)


FN_VMIN, FN_VMAX = 10.0, 80.0
FN_TICKS = list(range(10, 81, 10))
# The centre of the cluster moves from the lower left to the minimum in the upper right, on a bowed path
START_CENTER = np.array([0.20, 0.20])
FINAL_CENTER = np.array([0.80, 0.70])
BOW_AMP = 0.12
CLUSTER_SIGMA_MAX, CLUSTER_SIGMA_MIN = 0.20, 0.04

if args.quick:
    N_PTS = 260
    PTS_PER_FRAME = 20
    GRID = 44
else:
    N_PTS = 1500
    PTS_PER_FRAME = 27
    GRID = 70

NOISE = 1e-4       # declared noise of a point, as a share of its target value
FPS = 12
END_PAUSE_MS = 1800       # how long the final frame is held before the loop repeats

# The centre reaches FINAL_CENTER when this share of the stream is left, and stays there
HOLD_FRAC = 0.45

FN_LEVELS = 21     # colour levels of the function values

UNC_LEVELS = 20    # colour levels of the relative uncertainty and error, between REL_VMIN and REL_VMAX
REL_VMIN = 1e-3
REL_VMAX = 1.0

REL_UNC_LEVEL = 0.01      # the contour encloses the region with a relative uncertainty below this
CONTOUR_COLOR = "cyan"

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'docs', 'figures')
GIF_PATH = os.path.join(OUT_DIR, "stream_gp_local_learning.gif")
PNG_PATH = os.path.join(OUT_DIR, "stream_gp_local_learning_final.png")

np.random.seed(args.seed)


# --------------------------------------------------------------------------
# Build the input stream: a concentrated cluster sweeping a curved diagonal band
# --------------------------------------------------------------------------

def path_center(t):
    """Cluster centre at stream fraction t in [0, 1].

    The centre sweeps from START_CENTER to FINAL_CENTER along a gently bowed arc,
    reaching FINAL_CENTER at the start of the final HOLD_FRAC of the stream and
    then staying there, so the converged minimum is sampled for an extended time.
    """
    p = min(t / (1.0 - HOLD_FRAC), 1.0)          # path progress, then held at 1
    s = p * p * (3.0 - 2.0 * p)                   # smoothstep ease in/out
    base = START_CENTER + (FINAL_CENTER - START_CENTER) * s
    direction = FINAL_CENTER - START_CENTER
    normal = np.array([-direction[1], direction[0]])
    normal = normal / np.linalg.norm(normal)
    bow = BOW_AMP * np.sin(np.pi * p)            # single arc, zero at both ends
    c = base + bow * normal
    return float(np.clip(c[0], 0.03, 0.97)), float(np.clip(c[1], 0.03, 0.97))

def cluster_sigma(t):
    """Cluster width at stream fraction t: shrinks from MAX to MIN as t -> 1."""
    return CLUSTER_SIGMA_MIN + (CLUSTER_SIGMA_MAX - CLUSTER_SIGMA_MIN) * (1.0 - t) ** 1.5

ts = (np.arange(N_PTS) + 0.5) / N_PTS
centers = np.array([path_center(t) for t in ts])
sigmas = np.array([cluster_sigma(t) for t in ts])

# Draw each point from its cluster, resampling (not clipping) any point that
# lands outside [0, 1]^2 so samples never pile up on the boundary.
X_input = np.empty((N_PTS, 2))
for i in range(N_PTS):
    while True:
        p = centers[i] + np.random.normal(0.0, 1.0, 2) * sigmas[i]
        if 0.0 <= p[0] <= 1.0 and 0.0 <= p[1] <= 1.0:
            X_input[i] = p
            break
y_input = np.array([TARGET(xi) for xi in X_input]).reshape(-1, 1)


# --------------------------------------------------------------------------
# True target function on a grid (fixed reference)
# --------------------------------------------------------------------------

gx = np.linspace(0.0, 1.0, GRID)
GX, GY = np.meshgrid(gx, gx)
grid_pts = np.column_stack([GX.ravel(), GY.ravel()])
Z_true = np.array([TARGET(p) for p in grid_pts]).reshape(GRID, GRID)
vmin, vmax = FN_VMIN, FN_VMAX


# --------------------------------------------------------------------------
# Figure scaffolding
# --------------------------------------------------------------------------

plt.rcParams.update({"font.size": 13, "axes.titlesize": 14})
fig = plt.figure(figsize=(20.0, 5.2), dpi=100)

cmap_fn = plt.get_cmap("viridis", FN_LEVELS)   # 21 discrete colours over [FN_VMIN, FN_VMAX]
cmap_unc = plt.get_cmap("magma", UNC_LEVELS)
cmap_err = cmap_unc                            # error panel uses the same map as uncertainty
norm_fn = colors.Normalize(vmin=vmin, vmax=vmax)

extent = [0, 1, 0, 1]

# Manual layout: four image panels in a row, each followed (where needed) by a
# slim colour bar with room for its tick labels.
PB, PH, PW, CW = 0.10, 0.70, 0.190, 0.008      # bottom, height, panel/cbar widths
x = 0.028
axT = fig.add_axes([x, PB, PW, PH]);    x += PW + 0.006
cax_t = fig.add_axes([x, PB, CW, PH]);  x += CW + 0.034
axP = fig.add_axes([x, PB, PW, PH]);    x += PW + 0.006
cax_fn = fig.add_axes([x, PB, CW, PH]); x += CW + 0.034
axU = fig.add_axes([x, PB, PW, PH]);    x += PW + 0.006
cax_un = fig.add_axes([x, PB, CW, PH]); x += CW + 0.034
axE = fig.add_axes([x, PB, PW, PH]);    x += PW + 0.006
cax_er = fig.add_axes([x, PB, CW, PH])

# Panel 1: true function + data stream
axT.imshow(Z_true, origin="lower", extent=extent, cmap=cmap_fn,
           norm=norm_fn, aspect="auto")
old_scat = axT.scatter([], [], s=3, c="white", edgecolors="none", alpha=0.85,
                       zorder=3)
new_scat = axT.scatter([], [], s=12, c="red", edgecolors="white",
                       linewidths=0.3, zorder=4)
axT.set_title("Unknown target function\n+ stream of input points")

# Panel 2: prediction (full opacity); a contour marks relative uncertainty < 1%
pred_im = axP.imshow(np.zeros((GRID, GRID)), origin="lower", extent=extent,
                     cmap=cmap_fn, norm=norm_fn, aspect="auto", zorder=2)
axP.set_title("StreamGP prediction\n(cyan contour: relative uncertainty < 1%)")

# Panel 3: relative predictive uncertainty (log scale 0.1% .. 100%)
norm_rel = colors.LogNorm(vmin=REL_VMIN, vmax=REL_VMAX)
unc_im = axU.imshow(np.full((GRID, GRID), REL_VMIN), origin="lower", extent=extent,
                    cmap=cmap_unc, norm=norm_rel, aspect="auto")
axU.set_title("StreamGP relative uncertainty\n(std / |prediction|)")

# Panel 4: relative prediction error (log scale 0.1% .. 100%)
err_im = axE.imshow(np.full((GRID, GRID), REL_VMIN), origin="lower", extent=extent,
                    cmap=cmap_err, norm=norm_rel, aspect="auto")
axE.set_title("StreamGP relative error\n(|prediction $-$ truth| / |truth|)")

for ax in (axT, axP, axU, axE):
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel(r"$x_1$")
    ax.set_xticks([0, 0.5, 1]); ax.set_yticks([0, 0.5, 1])
axT.set_ylabel(r"$x_2$")
for ax in (axP, axU, axE):       # all panels share the same y-axis -> label once
    ax.set_yticklabels([])

# Colour bars (tick labels only, no axis labels). Panels 1 and 2 share the same
# function scale, each with its own bar for a symmetric four-panel layout.
cb_t = fig.colorbar(cm.ScalarMappable(norm=norm_fn, cmap=cmap_fn), cax=cax_t)
cb_t.set_ticks(FN_TICKS)
cb_fn = fig.colorbar(cm.ScalarMappable(norm=norm_fn, cmap=cmap_fn), cax=cax_fn)
cb_fn.set_ticks(FN_TICKS)
cb_un = fig.colorbar(cm.ScalarMappable(norm=norm_rel, cmap=cmap_unc), cax=cax_un)
cb_er = fig.colorbar(cm.ScalarMappable(norm=norm_rel, cmap=cmap_err), cax=cax_er)
# Log decade ticks labelled as percentages (0.1% .. 100%).
rel_ticks = [1e-3, 1e-2, 1e-1, 1e0]
rel_labels = ["0.1%", "1%", "10%", "100%"]
cb_un.set_ticks(rel_ticks); cb_un.set_ticklabels(rel_labels)
cb_er.set_ticks(rel_ticks); cb_er.set_ticklabels(rel_labels)

suptitle = fig.suptitle("0000 input points seen",
                        fontsize=18, x=0.5, y=0.955)

# Fine-tune the layout from the actual rendered label extents:
#  - horizontally: leave a small fixed left/right white margin, scaling the panel
#    block to fill the rest of the width;
#  - vertically: raise the panel bottoms so the white margin below the x1 labels
#    matches the white margin above the title.
_all_axes = [axT, cax_t, axP, cax_fn, axU, cax_un, axE, cax_er]
_panels = [axT, axP, axU, axE]
fig.canvas.draw()
_rend = fig.canvas.get_renderer()
_W, _H = fig.bbox.width, fig.bbox.height
_tb = {a: a.get_tightbbox(_rend) for a in _all_axes}
_xs0 = min(_tb[a].x0 for a in _all_axes) / _W
_xs1 = max(_tb[a].x1 for a in _all_axes) / _W
_axes_left = min(a.get_position().x0 for a in _all_axes)
_axes_right = max(a.get_position().x1 for a in _all_axes)
_L = _axes_left - _xs0
_R = _xs1 - _axes_right
_Wax = _axes_right - _axes_left
_margin = 0.011                                      # fixed L/R white margin (fraction)
_f = (1.0 - 2.0 * _margin - _L - _R) / _Wax          # scale to fill freed space
_new_left = _margin + _L
# vertical: match bottom white margin to the top (above-title) margin
_ylo = min(_tb[a].y0 for a in _panels) / _H
_top_margin = 1.0 - suptitle.get_window_extent(_rend).y1 / _H
_dPB = max(0.0, _top_margin - _ylo)                  # raise panel bottoms by this
for a in _all_axes:
    _p = a.get_position()
    _nx0 = _new_left + (_p.x0 - _axes_left) * _f
    a.set_position([_nx0, _p.y0 + _dPB, _p.width * _f, _p.height - _dPB])

print(f"layout: margin {_margin:.3f}  scale {_f:.3f}  "
      f"top {_top_margin:.3f}  bottom {_ylo:.3f}  dPB {_dPB:.3f}", flush=True)

contours = []
summary = [0.0, 0.0, 0.0]       # of the last frame, see the end of the script


# --------------------------------------------------------------------------
# Frame rendering
# --------------------------------------------------------------------------

def render_frame(n_seen):
    global contours

    mu, std = learner.predict(grid_pts)
    mu = mu.reshape(GRID, GRID)
    std = std.reshape(GRID, GRID)

    # Panel 2: prediction at full opacity, coloured on the function scale
    pred_im.set_data(mu)

    # Panels 3 & 4: relative uncertainty and relative error (clipped to the log range)
    rel_unc = std / np.maximum(np.abs(mu), 1e-9)
    rel_err = np.abs(mu - Z_true) / np.abs(Z_true)
    unc_im.set_data(np.clip(rel_unc, REL_VMIN, REL_VMAX))
    err_im.set_data(np.clip(rel_err, REL_VMIN, REL_VMAX))
    summary[:] = [np.mean(rel_err < REL_UNC_LEVEL), np.mean(rel_unc < REL_UNC_LEVEL),
                  np.mean(rel_err[rel_unc < REL_UNC_LEVEL] < REL_UNC_LEVEL)]

    # Contour bounding relative uncertainty < 1%, on panels 2, 3 and 4
    for c in contours:
        c.remove()
    contours = []
    for ax in (axP, axU, axE):
        contours.append(ax.contour(GX, GY, rel_unc, levels=[REL_UNC_LEVEL],
                                   colors=CONTOUR_COLOR, linewidths=1.8, zorder=4))

    # Panel 1: data stream (faded older, bright newest batch)
    new_lo = max(0, n_seen - PTS_PER_FRAME)
    old_scat.set_offsets(X_input[:new_lo] if new_lo > 0 else np.empty((0, 2)))
    new_scat.set_offsets(X_input[new_lo:n_seen])

    suptitle.set_text(f"{n_seen} input points seen")

    fig.canvas.draw()
    buf = np.asarray(fig.canvas.buffer_rgba())
    return Image.fromarray(buf[..., :3].copy())


# --------------------------------------------------------------------------
# Run the stream, collecting frames
# --------------------------------------------------------------------------

learner = StreamGP(random_state=args.seed)
frames = []
n_seen = 0
for i in range(N_PTS):
    learner.update(X_input[i], y_input[i], NOISE * np.abs(y_input[i]))
    n_seen += 1
    if args.final_only:
        if n_seen == N_PTS:
            frames.append(render_frame(n_seen))
    elif n_seen % PTS_PER_FRAME == 0 or n_seen == N_PTS:
        frames.append(render_frame(n_seen))
        print(f"frame {len(frames):3d}  ({n_seen}/{N_PTS} pts)", flush=True)

frames[-1].save(PNG_PATH)
print(f"\nFinal frame: relative error below 1% on {summary[0]:.0%} of the area, "
      f"relative uncertainty below 1% on {summary[1]:.0%}, "
      f"and the error is below 1% on {summary[2]:.0%} of that part")

if args.final_only:
    print(f"\nWrote {PNG_PATH} (final frame only; no GIF)")
else:
    # Hold on the final frame so viewers can read the end state. We lengthen the
    # final frame's *duration* rather than appending duplicate frames, because the
    # GIF optimiser collapses identical trailing frames (which would drop the hold).
    base_ms = int(1000 / FPS)
    durations = [base_ms] * len(frames)
    durations[-1] = END_PAUSE_MS
    # Save with a full per-frame palette (no shared/lossy quantization). Because
    # the colormaps are discretised into a fixed set of colours, unchanged regions
    # render as the same colour frame to frame, so the animation stays stable.
    frames[0].save(GIF_PATH, save_all=True, append_images=frames[1:],
                   duration=durations, loop=0, optimize=True)
    print(f"\nWrote {GIF_PATH}  ({len(frames)} frames, "
          f"{os.path.getsize(GIF_PATH) / 1e6:.1f} MB)")
    print(f"Wrote {PNG_PATH}")
