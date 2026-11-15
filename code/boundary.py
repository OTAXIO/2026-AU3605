"""Wang & Bai (2003): subpixel boundary gray-level sampling.

The paper fixes the zero-crossing / gradient tests but leaves several
implementation choices unspecified. Our choices are explicit: unnormalised
Prewitt, eight-neighbour Laplacian, mirror extension, strict sign changes,
at least two qualified edges per cell, and one sample per shared grid edge.
"""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage as ndi
from scipy.signal import find_peaks

PREWITT_X = np.array([[-1., 0., 1.]] * 3)
PREWITT_Y = PREWITT_X.T
LAPLACIAN_8 = np.ones((3, 3), dtype=float)
LAPLACIAN_8[1, 1] = -8.


@dataclass
class Samples:
    values: np.ndarray
    xy: np.ndarray
    alpha: np.ndarray
    endpoint_values: np.ndarray
    pixel_mask: np.ndarray
    cell_count: int
    candidate_count: int

    @property
    def mean(self):
        return float(np.mean(self.values)) if self.values.size else float('nan')


def derivatives(image, sigma=0.):
    f = np.asarray(image, dtype=np.float64)
    if f.ndim != 2 or min(f.shape) < 4:
        raise ValueError('A two-dimensional image of at least 4 by 4 is required.')
    if not np.isfinite(f).all() or sigma < 0:
        raise ValueError('Image must be finite and sigma nonnegative.')
    if sigma:
        f = ndi.gaussian_filter(f, sigma, mode='mirror', truncate=3.)
    gx = ndi.correlate(f, PREWITT_X, mode='mirror')
    gy = ndi.correlate(f, PREWITT_Y, mode='mirror')
    lap = ndi.correlate(f, LAPLACIAN_8, mode='mirror')
    return f, np.hypot(gx, gy), lap


def sample_from_fields(f, gradient, laplacian, T=40., gradient_gate=True,
                       require_cell=True, strict=True):
    """Interpolate f on L=0 at horizontal/vertical grid edges.

    A valid cell has >=2 edges meeting BOTH tests. Shared edges are counted
    once, avoiding implicit double weighting. The outer derivative ring is
    excluded. strict=False is a separately identified sensitivity variant.
    """
    f, g, l = [np.asarray(x, dtype=np.float64) for x in (f, gradient, laplacian)]
    if f.shape != g.shape or f.shape != l.shape or f.ndim != 2:
        raise ValueError('Field shapes must agree.')
    if T < 0:
        raise ValueError('T must be nonnegative.')

    def crossings(a, b):
        if strict:
            return (a * b < 0)
        return (a * b <= 0) & (a != b)

    h = crossings(l[:, :-1], l[:, 1:])
    v = crossings(l[:-1, :], l[1:, :])
    if gradient_gate:
        h &= (g[:, :-1] + g[:, 1:]) >= 2*T
        v &= (g[:-1, :] + g[1:, :]) >= 2*T
    h[[0, -1], :] = False
    h[:, [0, -1]] = False
    v[[0, -1], :] = False
    v[:, [0, -1]] = False
    n_candidate = int(h.sum() + v.sum())
    counts = (h[:-1, :].astype(int) + h[1:, :] + v[:, :-1] + v[:, 1:])
    cells = counts >= 2
    if require_cell:
        keep_h = np.zeros_like(h)
        keep_v = np.zeros_like(v)
        keep_h[:-1] |= cells
        keep_h[1:] |= cells
        keep_v[:, :-1] |= cells
        keep_v[:, 1:] |= cells
        h &= keep_h
        v &= keep_v
    vals, coords, alphas, endpoints = [], [], [], []
    mask = np.zeros_like(f, dtype=bool)
    for selected, dy, dx in ((h, 0, 1), (v, 1, 0)):
        y, x = np.nonzero(selected)
        a = -l[y, x] / (l[y+dy, x+dx] - l[y, x])
        left, right = f[y, x], f[y+dy, x+dx]
        vals.append(left + a * (right-left))
        coords.append(np.column_stack((x+a*dx, y+a*dy)))
        alphas.append(a)
        endpoints.append(np.column_stack((left, right)))
        mask[y, x] = True
        mask[y+dy, x+dx] = True
    return Samples(np.concatenate(vals), np.concatenate(coords),
                   np.concatenate(alphas), np.concatenate(endpoints),
                   mask, int(cells.sum()), n_candidate)


def boundary_samples(image, T=40., sigma=0., **kwargs):
    return sample_from_fields(*derivatives(image, sigma), T=T, **kwargs)


def histogram(values):
    # Bin j is [j-.5,j+.5), making integer gray values bin centres.
    return np.histogram(np.asarray(values), np.arange(257)-.5)[0].astype(float)


def dominant_peak(values, smooth=2.):
    h = ndi.gaussian_filter1d(histogram(values), smooth, mode='nearest')
    if not len(values):
        return float('nan')
    return float(np.argmax(h))


def cluster_thresholds(values, k, smooth=2., distance=25):
    """Peak/valley clustering, an explicit completion of paper section 4.2.

    k is the number of boundary classes, given from the experimental scene.
    Smooth the 256-bin histogram, choose k peaks by prominence, partition
    at intervening valleys, return the UNROUNDED mean of each cluster.
    No reference thresholds or segmentation labels enter this calculation.
    """
    values = np.asarray(values, dtype=float)
    if values.size == 0 or k < 1:
        raise ValueError('Nonempty samples and k>=1 are required.')
    h = ndi.gaussian_filter1d(histogram(values), smooth, mode='nearest')
    # find_peaks never reports the first or last bin, so a cluster sitting at
    # gray level 0 or 255 would be lost. Pad one zero on each side for peak
    # detection only; the padding never enters the clusters or their means.
    padded = np.pad(h, 1)
    peaks, props = find_peaks(padded, distance=distance,
                              prominence=max(h.max()*.005, 1e-12))
    peaks = peaks - 1
    if len(peaks) < k:
        raise ValueError(f'Only {len(peaks)} histogram peaks found for k={k}.')
    chosen = np.sort(peaks[np.argsort(props['prominences'], kind='stable')[-k:]])
    valleys = [int(a+np.argmin(h[a:b+1])) for a, b in zip(chosen[:-1], chosen[1:])]
    labels = np.searchsorted(valleys, values, side='right')
    means = np.array([values[labels == j].mean() for j in range(k)])
    return means, dict(peaks=chosen.tolist(), valleys=valleys,
                       counts=[int(np.sum(labels == j)) for j in range(k)])


def otsu(image):
    h = np.bincount(np.asarray(image, dtype=np.uint8).ravel(), minlength=256).astype(float)
    p = h / h.sum()
    w = np.cumsum(p)
    mu = np.cumsum(p*np.arange(256))
    score = np.full(256, -np.inf)
    good = (w > 0) & (w < 1-1e-15)
    score[good] = (mu[-1]*w[good]-mu[good])**2/(w[good]*(1-w[good]))
    return int(np.argmax(score)) if np.isfinite(score).any() else int(np.argmax(h))


def kapur(image):
    h = np.bincount(np.asarray(image, dtype=np.uint8).ravel(), minlength=256).astype(float)
    p = h/h.sum()
    w = np.cumsum(p)
    plog = np.zeros(256)
    nz = p > 0
    plog[nz] = p[nz]*np.log(p[nz])
    s = np.cumsum(plog)
    score = np.full(256, -np.inf)
    good = (w > 0) & (w < 1-1e-15)
    score[good] = (np.log(w[good])-s[good]/w[good]
                   +np.log(1-w[good])-(s[-1]-s[good])/(1-w[good]))
    return int(np.argmax(score)) if np.isfinite(score).any() else int(np.argmax(h))


def segment(image, threshold):
    if not np.isfinite(threshold):
        raise ValueError('No finite threshold: boundary sample set is empty.')
    return np.asarray(image) > threshold
