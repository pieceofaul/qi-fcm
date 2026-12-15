"""FCM baselines, the DBM baseline and the Quantum-Inspired FCM (QI-FCM).

All images are float arrays scaled to [0, 1]. Grayscale: (H, W). Color: (H, W, 3).
"""
import numpy as np
from scipy.ndimage import uniform_filter

EPS = 1e-10


def _feat(img):
    x = img.reshape(-1, img.shape[2]) if img.ndim == 3 else img.reshape(-1, 1)
    return x.astype(np.float64)


def _local_mean(img, size=3):
    if img.ndim == 3:
        return np.stack([uniform_filter(img[..., c], size) for c in range(img.shape[2])], -1)
    return uniform_filter(img, size)


def _membership(D, m):
    """FCM-type membership from a dissimilarity matrix D (n, c)."""
    D = np.maximum(D, EPS)
    w = D ** (-1.0 / (m - 1.0))
    return w / w.sum(1, keepdims=True)


def _init_centers(x, c, seed):
    """Deterministic k-means++ style seeding shared by every method."""
    rng = np.random.default_rng(seed)
    idx = [rng.integers(len(x))]
    for _ in range(1, c):
        d2 = np.min(((x[:, None, :] - x[idx][None]) ** 2).sum(-1), 1)
        idx.append(rng.choice(len(x), p=d2 / d2.sum()))
    return x[idx].copy()


def fcm(img, c, m=2.0, alpha=0.0, eps=1e-5, tmax=300, seed=0):
    """Standard FCM (alpha=0) or FCM_S1 of Chen & Zhang (alpha>0, mean-filtered term)."""
    x = _feat(img)
    xb = _feat(_local_mean(img)) if alpha > 0 else None
    v = _init_centers(x, c, seed)
    U = None
    for t in range(tmax):
        D = ((x[:, None, :] - v[None]) ** 2).sum(-1)
        if alpha > 0:
            D = D + alpha * ((xb[:, None, :] - v[None]) ** 2).sum(-1)
        Un = _membership(D, m)
        w = Un ** m
        num = w.T @ x + (alpha * (w.T @ xb) if alpha > 0 else 0)
        v = num / ((1 + alpha) * w.sum(0)[:, None])
        if U is not None and np.abs(Un - U).max() < eps:
            U = Un
            break
        U = Un
    return U, v, t + 1


def kfcm(img, c, m=2.0, sigma=None, eps=1e-5, tmax=300, seed=0):
    """Kernel FCM with Gaussian kernel (Zhang & Chen)."""
    x = _feat(img)
    if sigma is None:
        sigma = 2.0 * x.std()
    v = _init_centers(x, c, seed)
    U = None
    for t in range(tmax):
        K = np.exp(-((x[:, None, :] - v[None]) ** 2).sum(-1) / sigma ** 2)
        Un = _membership(1 - K, m)
        w = (Un ** m) * K
        v = (w.T @ x) / w.sum(0)[:, None]
        if U is not None and np.abs(Un - U).max() < eps:
            U = Un
            break
        U = Un
    return U, v, t + 1


def dbm_fcm(img, c, m=2.0, eps=1e-5, tmax=300, seed=0):
    """Direct Born-rule membership (DBM) baseline: theta = pi/2 * d / d_max, u ~ cos^2(theta/2)^(1/(m-1)),
    with the standard FCM prototype update. Not derived from an objective (see paper, Proposition 4)."""
    x = _feat(img)
    v = _init_centers(x, c, seed)
    U = None
    for t in range(tmax):
        d = np.sqrt(((x[:, None, :] - v[None]) ** 2).sum(-1))
        th = 0.5 * np.pi * d / np.maximum(d.max(1, keepdims=True), EPS)
        raw = np.cos(th / 2) ** 2
        w0 = raw ** (1 / (m - 1))
        Un = w0 / w0.sum(1, keepdims=True)
        w = Un ** m
        v = (w.T @ x) / w.sum(0)[:, None]
        if U is not None and np.abs(Un - U).max() < eps:
            U = Un
            break
        U = Un
    return U, v, t + 1


def qifcm(img, c, m=2.0, alpha=0.0, kappa=1.0, shots=None, eps=1e-5, tmax=300, seed=0):
    """QI-FCM (alpha = 0) and QI-FCM_S (alpha > 0).

    Each channel value x in [0,1] is angle-encoded as |psi(x)> = Ry(kappa*pi*x)|0>.
    Each cluster centre is a state Ry(phi_i)|0>. The pixel-centre dissimilarity is the
    single-qubit infidelity, i.e. the probability of reading |1> after Ry(-phi_i)Ry(theta_k):
        D_ik = mean_ch sin^2((theta_k - phi_i)/2)
    Objective: J = sum u^m [D(theta_k, phi_i) + alpha * D(theta_bar_k, phi_i)]
    Exact updates: FCM-type membership on D, and centre angle = weighted circular mean.
    shots: if given, D is estimated from finite Born-rule sampling (binomial), as on hardware.
    """
    rng = np.random.default_rng(seed + 12345)
    x = _feat(img)
    th = kappa * np.pi * x
    thb = kappa * np.pi * _feat(_local_mean(img)) if alpha > 0 else None
    phi = kappa * np.pi * _init_centers(x, c, seed)  # (c, ch)

    def infid(a):
        p = np.sin((a[:, None, :] - phi[None]) / 2) ** 2  # (n, c, ch)
        if shots:
            p = rng.binomial(shots, np.clip(p, 0, 1)) / shots
        return p.mean(-1)

    U = None
    for t in range(tmax):
        D = infid(th) + (alpha * infid(thb) if alpha > 0 else 0)
        Un = _membership(D, m)
        w = Un ** m
        S = w.T @ np.sin(th) + (alpha * (w.T @ np.sin(thb)) if alpha > 0 else 0)
        C = w.T @ np.cos(th) + (alpha * (w.T @ np.cos(thb)) if alpha > 0 else 0)
        phi = np.arctan2(S, C)
        if U is not None and np.abs(Un - U).max() < eps:
            U = Un
            break
        U = Un
    return U, phi / (kappa * np.pi), t + 1


def objective_qifcm(img, U, v, m=2.0, alpha=0.0, kappa=1.0):
    x = _feat(img)
    th, phi = kappa * np.pi * x, kappa * np.pi * v
    D = (np.sin((th[:, None, :] - phi[None]) / 2) ** 2).mean(-1)
    if alpha > 0:
        thb = kappa * np.pi * _feat(_local_mean(img))
        D = D + alpha * (np.sin((thb[:, None, :] - phi[None]) / 2) ** 2).mean(-1)
    return float(((U ** m) * D).sum())
