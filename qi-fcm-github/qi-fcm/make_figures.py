"""Figure 1 for the paper. Usage: python3 make_figures.py RESULTS_DIR FIG_DIR [BSDS_ROOT]

One example per image type (synthetic phantom, MRI slice z=90, BSDS500 100007 gray, 101027 color),
Gaussian noise sigma = 0.10.
"""
import sys, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
from scipy.optimize import linear_sum_assignment
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2]] + ([sys.argv[3]] if len(sys.argv) > 3 else [])
RES, FIG = sys.argv[1], sys.argv[2]
import run_experiments as R          # safe: its experiment loop runs only under __main__
R.BSDS = sys.argv[3] if len(sys.argv) > 3 else "BSDS500"
import qifcm as Q

os.makedirs(FIG, exist_ok=True)
INK = "#1f1f1f"
plt.rcParams.update({"font.family": "serif", "font.size": 8})
CLASS_COLORS = ["#2b2b2b", "#257de0", "#f47230", "#00b894"]   # background, CSF, GM, WM
CLASS_NAMES = ["Background", "CSF", "Grey matter", "White matter"]
CMAP = ListedColormap(CLASS_COLORS)


def matched(labels, gt, c):
    M = np.array([[np.sum((labels == i) & (gt == j)) for j in range(c)] for i in range(c)])
    r, cc = linear_sum_assignment(-M)
    return np.vectorize(dict(zip(r, cc)).get)(labels)


NAT_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#2b2b2b", "#9c9c9c"]


def by_brightness(img, labels):
    """Relabel segments from darkest (0) to brightest so colours are comparable across panels."""
    g = img.mean(-1) if img.ndim == 3 else img
    ks = np.unique(labels)
    order = ks[np.argsort([g[labels == k].mean() for k in ks])]
    out = np.zeros_like(labels)
    for rank, k in enumerate(order):
        out[labels == k] = rank
    return out


METHODS = [("FCM", lambda im, c: Q.fcm(im, c)),
           ("DBM", lambda im, c: Q.dbm_fcm(im, c)),
           ("QI-FCM", lambda im, c: Q.qifcm(im, c)),
           ("QI-FCM$_S$", lambda im, c: Q.qifcm(im, c, alpha=1.0))]
TITLES = {"synthetic": "Synthetic", "mri": "MRI", "nat-gray": "Natural\ngray", "nat-color": "Natural\ncolor"}

EXAMPLES = {"nat-gray": "100007", "nat-color": "101027"}   # both are in the 50-image sample
syn, syn_gt = R.phantom_gray()
mri, mri_gt = R.mni_slice(90)
ng, ng_gt = R.bsds(EXAMPLES["nat-gray"], gray=True)
nc, nc_gt = R.bsds(EXAMPLES["nat-color"], gray=False)
images = [("synthetic", syn, syn_gt, 4), ("mri", mri, mri_gt, 4), ("nat-gray", ng, ng_gt, 3), ("nat-color", nc, nc_gt, 3)]
fig = plt.figure(figsize=(7.16, 3.15))
gs = fig.add_gridspec(4, 6, wspace=0.04, hspace=0.08, left=0.065, right=0.995, top=0.935, bottom=0.085)
cols = ["Noisy input", "Ground truth"] + [m for m, _ in METHODS]
for r, (name, img0, gt, c) in enumerate(images):
    im = R.noisy(img0, "gauss", 0.10, 0)
    panels = [("img", im)]
    brain = gt > 0 if name == "mri" else None
    if isinstance(gt, list):
        panels.append(("nat", by_brightness(img0, gt[0])))
    else:
        panels.append(("cls", gt))
    for mname, f in METHODS:
        U, v, it = f(im, c)
        lab = U.argmax(1).reshape(img0.shape[:2])
        if isinstance(gt, list):
            panels.append(("nat", by_brightness(img0, lab)))
        else:
            m = matched(lab, gt, c)
            if brain is not None:
                m = np.where(brain, m, 0)          # MRI is evaluated inside the brain mask
            panels.append(("cls", m))
    for k, (kind, a) in enumerate(panels):
        ax = fig.add_subplot(gs[r, k])
        if kind == "cls":
            ax.imshow(a, cmap=CMAP, vmin=-0.5, vmax=3.5, interpolation="nearest")
        elif kind == "nat":
            ax.imshow(a, cmap=ListedColormap(NAT_COLORS), vmin=-0.5, vmax=7.5, interpolation="nearest")
        elif a.ndim == 2:
            ax.imshow(a, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
        else:
            ax.imshow(np.clip(a, 0, 1), interpolation="nearest")
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if r == 0:
            ax.set_title(cols[k], fontsize=8.5, color=INK, pad=3)
        if k == 0:
            ax.set_ylabel(TITLES[name], fontsize=8.5, color=INK)
fig.legend(handles=[Patch(facecolor=c, edgecolor="none", label=l) for c, l in zip(CLASS_COLORS, CLASS_NAMES)],
           loc="lower center", ncol=4, frameon=False, fontsize=8.5, handlelength=1.4, columnspacing=1.8)
fig.savefig(os.path.join(FIG, "fig_segmentation.pdf"))
fig.savefig(os.path.join(FIG, "fig_segmentation.png"), dpi=200)
print("figure written")
