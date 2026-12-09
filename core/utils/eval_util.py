import numpy as np


def psnr_metric(img_pred, img_gt, mask=None):
    ''' images in [0, 1]; optionally restricted to the pixels in mask '''
    diff = (img_pred - img_gt) ** 2
    mse = np.mean(diff[mask]) if mask is not None else np.mean(diff)
    return float(-10 * np.log10(mse))


class LogAffineAligner(object):
    r""" Brightness alignment for event-based reconstructions (Eq. 9):
            f(I) = exp(a * log I + b)   in the linearized domain I = (x/255)^g,
    i.e. a least-squares fit of log(gt^g + eps) ~ a * log(pred^g + eps) + b.
    Absolute brightness is not observable from events, so a and b are fitted
    per method and per sequence.

    The inputs are 8-bit gray images, so the fit is accumulated exactly with a
    256 x 256 joint histogram of (gt, pred) values; it can be computed jointly
    over all frames of a sequence ('sequence') or for a single frame ('frame').
    """
    def __init__(self, gamma=2.2, eps=1e-5):
        self.gamma, self.eps = gamma, eps
        self.lut = np.log((np.arange(256) / 255.) ** gamma + eps)
        self.hist = np.zeros((256, 256), dtype=np.float64)

    def add(self, pred_u8, gt_u8, mask=None):
        ''' accumulate (gt, pred) pairs; pred_u8 / gt_u8 are uint8 gray images '''
        p, g = pred_u8.reshape(-1), gt_u8.reshape(-1)
        if mask is not None:
            m = mask.reshape(-1)
            p, g = p[m], g[m]
        self.hist += np.bincount(g.astype(np.int64) * 256 + p.astype(np.int64),
                                 minlength=256 * 256).reshape(256, 256)

    def fit(self):
        n = self.hist.sum()
        X = self.lut[:, None]      # gt (rows)
        Y = self.lut[None, :]      # pred (cols)
        mx = (self.hist * X).sum() / n
        my = (self.hist * Y).sum() / n
        mxy = (self.hist * X * Y).sum() / n
        myy = (self.hist * Y * Y).sum() / n
        a = (mxy - mx * my) / (myy - my ** 2)
        b = mx - a * my
        return float(a), float(b)

    def apply(self, pred_u8, a, b):
        ''' returns the aligned uint8 image '''
        y = self.lut[pred_u8.astype(np.int64)] * a + b
        y = np.maximum(0, np.exp(y) - self.eps) ** (1 / self.gamma)
        return np.clip(y * 255, 0, 255).astype(np.uint8)


def bbox_from_mask(mask, minsz=128):
    ''' bounding box of the mask, grown around its center to at least
        minsz x minsz (NIQE needs >= 96 px), clamped to the image '''
    H, W = mask.shape
    ys, xs = np.where(mask)
    if ys.size == 0:
        return 0, H, 0, W
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    ch = min(H, max(y1 - y0, minsz))
    cw = min(W, max(x1 - x0, minsz))
    cy, cx = (y0 + y1) // 2, (x0 + x1) // 2
    y0 = max(0, cy - ch // 2); y1 = min(H, y0 + ch); y0 = max(0, y1 - ch)
    x0 = max(0, cx - cw // 2); x1 = min(W, x0 + cw); x0 = max(0, x1 - cw)
    return y0, y1, x0, x1


def human_crop(gray_u8, mask, bg=255, minsz=128):
    ''' no-reference evaluation input: pixels outside the human mask set to
        the background value, cropped to the (enlarged) human bounding box '''
    clean = gray_u8.copy()
    clean[~mask] = bg
    y0, y1, x0, x1 = bbox_from_mask(mask, minsz=minsz)
    return clean[y0:y1, x0:x1]


NR_METRICS = ['niqe', 'brisque', 'musiq']   # niqe / brisque: lower is better, musiq: higher


class NoReferenceIQA(object):
    ''' NIQE / BRISQUE / MUSIQ (pyiqa) on gray uint8 images '''
    def __init__(self, device='cuda'):
        import torch
        import pyiqa
        self.torch = torch
        self.device = device
        self.metrics = {n: pyiqa.create_metric(n, device=device) for n in NR_METRICS}

    def __call__(self, gray_u8):
        t = self.torch.from_numpy(gray_u8.astype('float32') / 255.)[None, None]
        t = t.repeat(1, 3, 1, 1).to(self.device)
        with self.torch.no_grad():
            return {n: float(m(t).item()) for n, m in self.metrics.items()}
