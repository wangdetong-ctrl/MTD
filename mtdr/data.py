"""Only perform SLIC on the post-phase image once,
 and retain the original size and pixel-by-pixel correspondence for the two phases."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter
from scipy.io import loadmat
from skimage.segmentation import slic


@dataclass
class Scene:
    name: str
    x1: np.ndarray
    x2: np.ndarray
    labels: np.ndarray
    modalities: tuple
    gt_path: Path
    sigma: float
    clip: float


FILES = {
    "tianhe": ("im1.bmp", "im2.bmp", "im3.bmp", ("optical", "optical")),
    "shuguang": ("im1.png", "im2.png", "im3.png", ("sar", "optical")),
    "river": ("T1.png", "T2.png", "GT.png", ("sar", "optical")),
}


def read_image(path):
    with Image.open(path) as image:
        x = np.array(image.convert("L") if image.mode == "P" else image)
    if x.ndim == 2:
        return x[..., None]
    if x.ndim != 3 or x.shape[-1] not in (1, 3, 4):
        raise ValueError(f"Unsupported image format: {path}")
    return x[..., :3]


def minmax(x):
    x = np.asarray(x, dtype=np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Image or score contains nonfinite values.")
    low, high = x.min(), x.max()
    if low == high:
        return np.zeros_like(x, dtype=np.float32)
    return ((x - low) / (high - low)).astype(np.float32)


def standardize(x):
    x = np.asarray(x, dtype=np.float64)
    std = x.std(axis=(0, 1), keepdims=True)
    return ((x - x.mean(axis=(0, 1), keepdims=True)) / np.where(std > 0, std, 1)).astype(np.float32)


def preprocess(a, b, modalities):
    """ In this function, Optical pairs are normalized respectively.
        For the mixed pair, only the logarithm of SAR is taken, 
        and the two time phases are standardized channel by channel."""
    if "sar" not in modalities:
        return minmax(a), minmax(b)
    inputs = []
    for x, modality in zip((a, b), modalities):
        if not np.isfinite(x).all():
            raise ValueError("Image contains nonfinite values.")
        if modality == "sar":
            if np.any(x < 0):
                raise ValueError("SAR intensities must be nonnegative.")
            x = np.log1p(x.astype(np.float64))
        inputs.append(standardize(x))
    return tuple(inputs)


def local_alignment(a, b, labels, sigma, clip):
    #Preprocessing steps
    """Unify channel alignment:  Only use the input image and share the SLIC partition."""
    ids = labels.ravel()
    sizes = np.bincount(ids)

    def describe(image):
        flat = image.reshape(-1, image.shape[-1])
        mean = flat.mean(0, dtype=np.float64).astype(np.float32)
        std = flat.std(0, dtype=np.float64).astype(np.float32)
        lo, hi = np.percentile(flat, [25, 75], axis=0).astype(np.float32)
        scale = np.where(hi > lo, hi - lo, np.where(std > 0, std, 1))

        
        local = gaussian_filter(image, sigma=(sigma, sigma, 0))
        means = [np.bincount(ids, weights=band) / sizes for band in flat.T]
        region = np.stack(means, axis=1).astype(np.float32)[labels]
        aligned = (0.5 * (local + region) - mean) / scale
        return aligned, mean, std

    x, mean_a, sd_a = describe(a)
    y, mean_b, sd_b = describe(b)
    
    covariance = np.mean((a - mean_a) * (b - mean_b), axis=(0, 1), dtype=np.float64)
    y *= np.where(covariance < 0, -1.0, 1.0)

    #The greater the degree of gray-scale dispersion or the difference in gain between two periods, the more necessary it is to limit extreme responses.
    #Use the same symmetrical range for all bands. It only acts on the input, and the training perturbation and q(1+r) are not trimmed.
    ratio = np.divide(sd_a, sd_b, out=np.ones_like(sd_a), where=(sd_a > 0) & (sd_b > 0))
    spread = max(sd_a.max(), sd_b.max(), np.abs(np.log(ratio)).max(), 1e-8)
    bound = min(clip / spread, max(np.abs(x).max(), np.abs(y).max()))
    if bound == 0:
        return np.zeros_like(x), np.zeros_like(y)
    return tuple(0.5 + np.clip(z, -bound, bound) / (2 * bound) for z in (x, y))


def load_scene(root, name, segments, compactness, sigma, clip):
    folder = root / name
    if name == "texas":
        
        mat = loadmat(folder / "Cross-sensor-Bastrop-data.mat",
                      variable_names=["t1_L5", "t2_L5"])
        a = mat["t1_L5"][..., [4, 3, 2]]
        b = mat["t2_L5"][..., [3, 3, 2]]
        gt_name, modalities = "GT.png", ("optical", "optical")
    else:
        first, second, gt_name, modalities = FILES[name]
        a, b = read_image(folder / first), read_image(folder / second)
    if a.shape[:2] != b.shape[:2]:
        raise ValueError(f"{name}: image sizes differ.")

    # Perform SLIC only once on the post-phase image, 
    # and all other related operations share this partition.
    image = minmax(b)
    if image.shape[-1] == 1:
        image = np.repeat(image, 3, axis=-1)
    labels = slic(image, n_segments=segments, compactness=compactness, start_label=0,
                  channel_axis=-1, convert2lab=True, enforce_connectivity=True)
    _, ids = np.unique(labels, return_inverse=True)
    labels = ids.reshape(labels.shape).astype(np.int64)

    a, b = preprocess(a, b, modalities)
    if a.shape[-1] != b.shape[-1]:
        a, b = [np.repeat(x, 3, axis=-1) if x.shape[-1] == 1 else x for x in (a, b)]
    if a.shape != b.shape:
        raise ValueError(f"{name}: unmatched channels.")
    a, b = local_alignment(a, b, labels, sigma, clip)
    return Scene(name, np.ascontiguousarray(a), np.ascontiguousarray(b),
                 labels, modalities, folder / gt_name, sigma, clip)


def load_ground_truth(scene):
    """It is only used for recording scores and error graphs。"""
    gt = read_image(scene.gt_path)
    if gt.shape[:2] != scene.labels.shape:
        raise ValueError(f"GT size mismatch: {scene.gt_path}")
    if gt.shape[-1] == 3 and not np.all(gt == gt[..., :1]):
        raise ValueError(f"Expected grayscale GT: {scene.gt_path}")
    gt = gt[..., 0]
    return gt.astype(bool) if gt.max() <= 1 else gt >= 200
