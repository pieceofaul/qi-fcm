"""Experiments for the QI-FCM paper on four image types.

Usage: python3 run_experiments.py OUTDIR [BSDS_ROOT]
  BSDS_ROOT: folder that contains data/{images,groundTruth}/test (default: ./BSDS500)

Image sets
  synthetic : one brain-like 4-class phantom, 5 noise realizations per condition (exact ground truth)
  mri       : 15 axial slices (z = 60, 65, ..., 130) of the MNI152 2009 T1 template (nilearn);
              labels = arg-max of CSF/GM/WM maps, scored inside the brain mask
  nat-gray  : 50 BSDS500 test images (random sample, seed 0), grayscale, downsampled x2
  nat-color : the same 50 images in RGB, downsampled x2

Writes results.csv, shots.csv, convergence.csv into OUTDIR.
"""
import sys, os, time, csv, glob
import numpy as np
import scipy.io as sio
from scipy.optimize import linear_sum_assignment
from skimage import io as skio, color as skcolor
from skimage.transform import rescale
from skimage.util import random_noise
import qifcm as Q

OUT = sys.argv[1] if len(sys.argv) > 1 else "results"
BSDS = sys.argv[2] if len(sys.argv) > 2 else "BSDS500"

MRI_SLICES = list(range(60, 131, 5))      # 15 slices
N_NATURAL = 50
NAT_SCALE = 0.5


# ----------------------------------------------------------------------------- images
def phantom_gray(n=128):
    """Brain-like 4-class phantom: background, CSF, GM, WM (intensities 0.05/0.30/0.55/0.80)."""
    yy, xx = np.mgrid[-1:1:n * 1j, -1:1:n * 1j]
    lab = np.zeros((n, n), int)
    lab[(xx / 0.85) ** 2 + (yy / 0.95) ** 2 < 1] = 1                 # CSF shell
    lab[(xx / 0.78) ** 2 + (yy / 0.88) ** 2 < 1] = 2                 # GM
    wm = ((xx / 0.55) ** 2 + (yy / 0.68) ** 2 < 1)
    lab[wm] = 3                                                      # WM
    lab[((xx - 0.18) / 0.12) ** 2 + (yy / 0.30) ** 2 < 1] = 1        # ventricles
    lab[((xx + 0.18) / 0.12) ** 2 + (yy / 0.30) ** 2 < 1] = 1
    lab[(np.abs(xx) < 0.035) & wm] = 2                               # thin GM strip
    levels = np.array([0.05, 0.30, 0.55, 0.80])
    return levels[lab], lab


_MNI = None


def mni_slice(z):
    """Skull-stripped MNI152 T1 slice; labels 0=background, 1=CSF, 2=GM, 3=WM (arg-max of maps)."""
    global _MNI
    if _MNI is None:
        from nilearn import datasets as D
        _MNI = [D.load_mni152_template(resolution=1).get_fdata(),
                D.load_mni152_gm_template(resolution=1).get_fdata(),
                D.load_mni152_wm_template(resolution=1).get_fdata(),
                D.load_mni152_brain_mask(resolution=1).get_fdata()]
    t1, gm, wm, mask = (v[:, :, z] for v in _MNI)
    mask = mask > 0.5
    csf = np.clip(1 - gm - wm, 0, 1)
    lab = np.where(mask, 1 + np.argmax(np.stack([csf, gm, wm]), 0), 0)
    img = np.where(mask, t1, 0.0)
    img = (img - img.min()) / (img.max() - img.min())
    return np.rot90(img).copy(), np.rot90(lab).copy()


def bsds_ids():
    ids = sorted(os.path.basename(f)[:-4] for f in glob.glob(os.path.join(BSDS, "data", "images", "test", "*.jpg")))
    rng = np.random.default_rng(0)
    return sorted(rng.choice(ids, N_NATURAL, replace=False).tolist())


def bsds(img_id, gray):
    im = skio.imread(os.path.join(BSDS, "data", "images", "test", f"{img_id}.jpg")) / 255.0
    im = rescale(im, NAT_SCALE, anti_aliasing=True, channel_axis=-1)
    if gray:
        im = skcolor.rgb2gray(im)
    g = sio.loadmat(os.path.join(BSDS, "data", "groundTruth", "test", f"{img_id}.mat"))["groundTruth"][0]
    h, w = im.shape[:2]
    gts = [g[i]["Segmentation"][0, 0].astype(int)[::2, ::2][:h, :w] for i in range(len(g))]
    return np.clip(im, 0, 1), gts


# ----------------------------------------------------------------------------- metrics
def sa_dice(U, gt, tissue_only=False):
    """SA and mean Dice after Hungarian label matching.
    tissue_only=True (MRI): score inside the brain mask (gt > 0) over classes 1..c-1."""
    pred, g, c = U.argmax(1), gt.ravel(), U.shape[1]
    M = np.array([[np.sum((pred == i) & (g == j)) for j in range(c)] for i in range(c)])
    r, cc = linear_sum_assignment(-M)
    p = np.vectorize(dict(zip(r, cc)).get)(pred)
    sel = g > 0 if tissue_only else np.ones_like(g, bool)
    classes = range(1, c) if tissue_only else range(c)
    sa = (p[sel] == g[sel]).mean()
    dice = np.mean([2 * np.sum((p[sel] == k) & (g[sel] == k)) / max(np.sum(p[sel] == k) + np.sum(g[sel] == k), 1)
                    for k in classes])
    return sa, dice


def _contingency(a, b):
    _, ai = np.unique(a, return_inverse=True)
    _, bi = np.unique(b, return_inverse=True)
    T = np.zeros((ai.max() + 1, bi.max() + 1))
    np.add.at(T, (ai, bi), 1)
    return T


def pri_voi(pred, gts):
    """Probabilistic Rand Index and Variation of Information, averaged over annotators."""
    pris, vois = [], []
    for g in gts:
        T = _contingency(pred.ravel(), g.ravel())
        n = T.sum()
        comb = lambda x: (x * (x - 1) / 2).sum()
        sij, si, sj, tot = comb(T), comb(T.sum(1)), comb(T.sum(0)), n * (n - 1) / 2
        pris.append((tot + 2 * sij - si - sj) / tot)
        P = T / n
        pi, pj = P.sum(1), P.sum(0)
        H = lambda p: -(p[p > 0] * np.log(p[p > 0])).sum()
        nz = P > 0
        I = (P[nz] * np.log(P[nz] / np.outer(pi, pj)[nz])).sum()
        vois.append(H(pi) + H(pj) - 2 * I)
    return float(np.mean(pris)), float(np.mean(vois))


# ----------------------------------------------------------------------------- setup
METHODS = {
    "FCM": lambda im, c, s: Q.fcm(im, c, seed=s),
    "DBM": lambda im, c, s: Q.dbm_fcm(im, c, seed=s),
    "KFCM": lambda im, c, s: Q.kfcm(im, c, seed=s),
    "QI-FCM": lambda im, c, s: Q.qifcm(im, c, seed=s),
    "FCM_S1": lambda im, c, s: Q.fcm(im, c, alpha=1.0, seed=s),
    "QI-FCM_S": lambda im, c, s: Q.qifcm(im, c, alpha=1.0, seed=s),
}
NOISES = [("none", 0.0), ("gauss", 0.05), ("gauss", 0.10), ("s&p", 0.05)]


def noisy(img0, nt, lvl, s):
    if nt == "none":
        return img0
    if nt == "gauss":
        return np.clip(random_noise(img0, mode="gaussian", var=lvl ** 2, rng=100 + s), 0, 1)
    return np.clip(random_noise(img0, mode="s&p", amount=lvl, rng=100 + s), 0, 1)


def image_sets():
    """Yields (type, image_id, image, ground_truth, n_clusters, noise_seeds)."""
    syn, syn_gt = phantom_gray()
    yield "synthetic", "phantom", syn, syn_gt, 4, range(5)
    for z in MRI_SLICES:
        im, gt = mni_slice(z)
        yield "mri", f"z{z}", im, gt, 4, [z]
    for i in bsds_ids():
        im, gt = bsds(i, gray=True)
        yield "nat-gray", i, im, gt, 3, [int(i) % 1000]
    for i in bsds_ids():
        im, gt = bsds(i, gray=False)
        yield "nat-color", i, im, gt, 3, [int(i) % 1000]


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    rows, t_start, last = [], time.time(), None
    for kind, iid, img0, gt, c, seeds in image_sets():
        if kind != last:
            print(f"[{time.time() - t_start:6.0f}s] {kind} ...", flush=True)
            last = kind
        for nt, lvl in NOISES:
            for s in seeds:
                im = noisy(img0, nt, lvl, s)
                for mname, f in METHODS.items():
                    t0 = time.time()
                    U, v, it = f(im, c, 0)
                    row = dict(type=kind, image=iid, noise=nt, level=lvl, seed=s, method=mname, iters=it,
                               time=time.time() - t0, PC=float((U ** 2).sum(1).mean()))
                    if isinstance(gt, list):
                        pri, voi = pri_voi(U.argmax(1).reshape(img0.shape[:2]), gt)
                        row.update(SA=np.nan, Dice=np.nan, PRI=pri, VoI=voi)
                    else:
                        sa, dice = sa_dice(U, gt, tissue_only=(kind == "mri"))
                        row.update(SA=sa, Dice=dice, PRI=np.nan, VoI=np.nan)
                    rows.append(row)
                if nt == "none":
                    break                         # clean image: one run is enough
    with open(os.path.join(OUT, "results.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=rows[0].keys()); w.writeheader(); w.writerows(rows)
    print(f"[{time.time() - t_start:6.0f}s] segmentation runs done ({len(rows)} rows)", flush=True)

    # Shot-noise experiment (finite Born-rule sampling): synthetic phantom, Gaussian 0.10
    img0, gt = phantom_gray()
    shot_rows = []
    for shots in [16, 64, 256, 1024, None]:
        for s in range(5):
            U, v, it = Q.qifcm(noisy(img0, "gauss", 0.10, s), 4, shots=shots, seed=0, tmax=100)
            sa, dice = sa_dice(U, gt)
            shot_rows.append(dict(shots=shots or 0, seed=s, SA=sa, Dice=dice))
    with open(os.path.join(OUT, "shots.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=shot_rows[0].keys()); w.writeheader(); w.writerows(shot_rows)

    # Monotone-objective check
    conv = []
    im = noisy(img0, "gauss", 0.10, 0)
    for alpha in [0.0, 1.0]:
        for T in range(1, 31):
            U, v, it = Q.qifcm(im, 4, alpha=alpha, tmax=T, eps=0, seed=0)
            conv.append(dict(alpha=alpha, iter=T, J=Q.objective_qifcm(im, U, v, alpha=alpha)))
    with open(os.path.join(OUT, "convergence.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=conv[0].keys()); w.writeheader(); w.writerows(conv)
    print(f"[{time.time() - t_start:6.0f}s] all done", flush=True)
