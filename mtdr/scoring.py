"""     Formula (5)–(8). Only the RPCA input is averaged over superpixels, 
        while q is always computed pixel-wise.
"""
import numpy as np
import torch
from skimage.filters import threshold_otsu

from .data import minmax
from .rpca import rpca_admm


def threshold_score(score):
    normalized = minmax(score)
    tau = 0.0 if normalized.max() == 0 else float(threshold_otsu(normalized))
    distance = np.abs(normalized - tau)
    weights = distance / (distance.max() + 1e-8)
    return normalized, normalized > tau, weights, tau


@torch.no_grad()
def infer(teacher, x1, x2, regions, rpca_lambda):
    teacher.eval()
    ids = regions.ravel()
    counts = np.bincount(ids)
    sums = np.zeros((len(counts), teacher[-1].out_features), dtype=np.float64)
    q = np.empty(len(ids), dtype=np.float64)
    # Inference in chunks to limit GPU memory usage.
    chunk = 8192
    for start in range(0, len(ids), chunk):
        part = slice(start, start + chunk)
        d = (teacher(x1[part]) - teacher(x2[part])).cpu().numpy().astype(np.float64)
        # q_p = ||d_p||² / c，Preserve pixel-wise differences within each superpixel.
        q[part] = np.mean(d * d, axis=1)
        for channel in range(d.shape[1]):
            sums[:, channel] += np.bincount(ids[part], weights=d[:, channel],
                                           minlength=len(counts))

    sparse = rpca_admm(sums / counts[:, None], lam=rpca_lambda)
    row_norm = np.linalg.norm(sparse, axis=1)
    r = row_norm[regions]
    q = q.reshape(regions.shape)
    normalized, labels, weights, tau = threshold_score(q * (1.0 + r))
    return dict(normalized=normalized, labels=labels, weights=weights, threshold=tau,
                q=q, r=r, sparse=int(np.count_nonzero(row_norm)))
