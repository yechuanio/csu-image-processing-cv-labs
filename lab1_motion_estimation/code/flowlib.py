# -*- coding: utf-8 -*-
"""Optical-flow experiment library: dense pyramidal Lucas-Kanade, Horn-Schunck,
Farneback wrapper, metrics and visualisation helpers."""
import cv2
import numpy as np


# --------------------------------------------------------------------------
# I/O
# --------------------------------------------------------------------------
def load_frames(path):
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    return frames


def gray01(frame):
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return frame.astype(np.float32) / 255.0


def skin_mask(frame, ksize=9):
    """Rough skin segmentation in YCrCb (hand vs. grey desk)."""
    ycrcb = cv2.cvtColor(frame, cv2.COLOR_BGR2YCrCb)
    y, cr, cb = cv2.split(ycrcb)
    m = ((cr > 133) & (cr < 180) & (cb > 70) & (cb < 130) & (y > 35)).astype(np.uint8)
    k = np.ones((ksize, ksize), np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k, iterations=2)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, k, iterations=1)
    # keep the largest component
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, 8)
    if n > 1:
        idx = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        m = (lab == idx).astype(np.uint8)
    # fill holes
    ff = m.copy()
    h, w = m.shape
    mask_ff = np.zeros((h + 2, w + 2), np.uint8)
    cv2.floodFill(ff, mask_ff, (0, 0), 1)
    m = m | (1 - ff)
    return m.astype(bool)


# --------------------------------------------------------------------------
# Dense pyramidal Lucas-Kanade
# --------------------------------------------------------------------------
def _grad(img):
    gx = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3, scale=1.0 / 8.0)
    gy = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3, scale=1.0 / 8.0)
    return gx, gy


def dense_lk(I0, I1, levels=3, win=15, sigma=None, iters=3,
             noise_thr=0.0002, max_flow=None, return_conf=False):
    """Dense optical flow with local Lucas-Kanade + Gaussian window + image pyramid.

    Parameters
    ----------
    I0, I1 : float32 HxW images in [0, 1]
    levels : number of pyramid levels
    win : window size (pixels) used for the Gaussian weighted neighbourhood
    sigma : Gaussian standard deviation of the window (default win/4)
    iters : warp iterations per pyramid level
    noise_thr : eigenvalue threshold on the minimum eigenvalue of the
                structure tensor; pixels below it are treated as flat/noisy
                and get zero update (analogous to opticalFlowLK NoiseThreshold)
    """
    if sigma is None:
        sigma = max(1.0, win / 4.0)
    p0 = [I0]
    p1 = [I1]
    for _ in range(levels - 1):
        p0.append(cv2.pyrDown(p0[-1]))
        p1.append(cv2.pyrDown(p1[-1]))

    u = None
    v = None
    for lvl in range(levels - 1, -1, -1):
        a = p0[lvl]
        b = p1[lvl]
        h, w = a.shape
        if u is None:
            u = np.zeros((h, w), np.float32)
            v = np.zeros((h, w), np.float32)
        else:
            u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
            v = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for _ in range(iters):
            mapx = xx + u
            mapy = yy + v
            bw = cv2.remap(b, mapx, mapy, cv2.INTER_LINEAR,
                           borderMode=cv2.BORDER_REPLICATE)
            it = bw - a
            gx0, gy0 = _grad(a)
            gx1, gy1 = _grad(bw)
            ix = 0.5 * (gx0 + gx1)
            iy = 0.5 * (gy0 + gy1)
            # Gaussian-weighted neighbourhood sums (structure tensor + rhs)
            # un-normalised Gaussian window sums (weights sum to 2*pi*sigma^2),
            # so that the threshold is on the same scale as MATLAB's
            # opticalFlowLK NoiseThreshold.
            wnorm = 2.0 * np.pi * sigma * sigma
            sxx = cv2.GaussianBlur(ix * ix, (0, 0), sigma) * wnorm
            sxy = cv2.GaussianBlur(ix * iy, (0, 0), sigma) * wnorm
            syy = cv2.GaussianBlur(iy * iy, (0, 0), sigma) * wnorm
            sxt = cv2.GaussianBlur(ix * it, (0, 0), sigma) * wnorm
            syt = cv2.GaussianBlur(iy * it, (0, 0), sigma) * wnorm

            tr = sxx + syy
            disc = np.sqrt((sxx - syy) ** 2 + 4.0 * sxy * sxy)
            lam_min = 0.5 * (tr - disc)
            valid = lam_min > noise_thr

            det = sxx * syy - sxy * sxy
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            du = (sxy * syt - syy * sxt) / det
            dv = (sxy * sxt - sxx * syt) / det
            # Tikhonov-like damping for nearly singular pixels
            du = np.where(valid, du, 0.0).astype(np.float32)
            dv = np.where(valid, dv, 0.0).astype(np.float32)
            if max_flow is not None:
                du = np.clip(du, -max_flow, max_flow)
                dv = np.clip(dv, -max_flow, max_flow)
            u = u + du
            v = v + dv
    if return_conf:
        # return the smallest eigenvalue map at the finest level
        gx, gy = _grad(I0)
        wnorm = 2.0 * np.pi * sigma * sigma
        sxx = cv2.GaussianBlur(gx * gx, (0, 0), sigma) * wnorm
        sxy = cv2.GaussianBlur(gx * gy, (0, 0), sigma) * wnorm
        syy = cv2.GaussianBlur(gy * gy, (0, 0), sigma) * wnorm
        tr = sxx + syy
        lam = 0.5 * (tr - np.sqrt((sxx - syy) ** 2 + 4.0 * sxy * sxy))
        return u, v, lam.astype(np.float32)
    return u, v


# --------------------------------------------------------------------------
# Horn-Schunck (multi-scale, warped)
# --------------------------------------------------------------------------
def horn_schunck(I0, I1, alpha=10.0, iters=200, levels=1, warped=False,
                 init=None):
    """Classic Horn-Schunck with optional coarse-to-fine grid and warping.

    alpha : smoothness weight (larger -> smoother, less detail)
    iters : Jacobi iterations per level
    levels: 1 = single scale, >1 = pyramid
    warped: if True, use warping (nonlinear) iterations at each level
    """
    p0 = [I0]
    p1 = [I1]
    for _ in range(levels - 1):
        p0.append(cv2.pyrDown(p0[-1]))
        p1.append(cv2.pyrDown(p1[-1]))
    u = v = None
    for lvl in range(levels - 1, -1, -1):
        a = p0[lvl]
        b = p1[lvl]
        h, w = a.shape
        if u is None:
            u = np.zeros((h, w), np.float32)
            v = np.zeros((h, w), np.float32)
        else:
            u = cv2.resize(u, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
            v = cv2.resize(v, (w, h), interpolation=cv2.INTER_LINEAR) * 2.0
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        for k in range(iters):
            if warped:
                bw = cv2.remap(b, xx + u, yy + v, cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_REPLICATE)
            else:
                bw = b
            it = bw - a
            gx0, gy0 = _grad(a)
            gx1, gy1 = _grad(bw)
            ix = 0.5 * (gx0 + gx1)
            iy = 0.5 * (gy0 + gy1)
            # 4-neighbour average (Neumann-like replication at borders)
            ua = cv2.blur(u, (3, 3), borderType=cv2.BORDER_REFLECT)
            va = cv2.blur(v, (3, 3), borderType=cv2.BORDER_REFLECT)
            # remove self contribution to get 4-neighbour mean
            ua = (ua * 9.0 - u) / 8.0
            va = (va * 9.0 - v) / 8.0
            num = ix * ua + iy * va + it
            den = alpha * alpha + ix * ix + iy * iy
            u = ua - ix * num / den
            v = va - iy * num / den
            if warped and max(levels, 1) > 1 and k % 5 == 4:
                pass
    return u, v


# --------------------------------------------------------------------------
# Farneback
# --------------------------------------------------------------------------
def farneback(I0, I1, pyr_scale=0.5, levels=3, winsize=15, iterations=3,
              poly_n=5, poly_sigma=1.2, flags=0):
    a8 = np.clip(I0 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    b8 = np.clip(I1 * 255.0 + 0.5, 0, 255).astype(np.uint8)
    return cv2.calcOpticalFlowFarneback(a8, b8, None, pyr_scale, levels,
                                        winsize, iterations, poly_n,
                                        poly_sigma, flags)


# --------------------------------------------------------------------------
# Metrics
# --------------------------------------------------------------------------
def warp_residual(I0, I1, flow):
    """Mean absolute brightness residual after warping I1 back by flow."""
    h, w = I0.shape
    xx, yy = np.meshgrid(np.arange(w, dtype=np.float32),
                         np.arange(h, dtype=np.float32))
    u = flow[..., 0]
    v = flow[..., 1]
    iw = cv2.remap(I1, xx + u, yy + v, cv2.INTER_LINEAR,
                   borderMode=cv2.BORDER_REPLICATE)
    return float(np.mean(np.abs(iw - I0)) * 255.0)


def epe_like(flow_a, flow_b):
    return float(np.mean(np.sqrt((flow_a[..., 0] - flow_b[..., 0]) ** 2 +
                                 (flow_a[..., 1] - flow_b[..., 1]) ** 2)))


def region_stats(flow, mask):
    mag = np.sqrt(flow[..., 0] ** 2 + flow[..., 1] ** 2)
    vals = mag[mask]
    if vals.size == 0:
        return float('nan'), float('nan'), float('nan')
    return float(vals.mean()), float(np.median(vals)), float(vals.std())


# --------------------------------------------------------------------------
# Visualisation
# --------------------------------------------------------------------------
def flow_to_bgr(flow, max_mag=None, wheel_radius=None):
    """Colour-code flow using Middlebury-style hue wheel; brightness ~ magnitude."""
    u = flow[..., 0]
    v = flow[..., 1]
    mag = np.sqrt(u * u + v * v)
    ang = np.arctan2(v, u)  # -pi..pi (image coordinates, y down)
    hsv = np.zeros(flow.shape[:2] + (3,), np.uint8)
    hsv[..., 0] = ((ang / (2 * np.pi)) % 1.0 * 179).astype(np.uint8)
    hsv[..., 1] = 255
    if max_mag is None:
        max_mag = max(1e-6, float(np.percentile(mag, 99.5)))
    if wheel_radius is None:
        wheel_radius = max_mag
    hsv[..., 2] = np.clip(mag / wheel_radius, 0, 1) * 255
    hsv[..., 2] = hsv[..., 2].astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)


def draw_quiver(ax, frame_bgr, flow, step=20, scale=1.0, color_by_dir=True,
                cmap=None, max_mag=None, alpha=0.9, lw=1.0, min_mag=0.3):
    """Draw flow quiver on an image using matplotlib quiver (subsampled)."""
    h, w = flow.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB) / 255.0
    ax.imshow(rgb)
    ys = np.arange(step // 2, h, step)
    xs = np.arange(step // 2, w, step)
    xx, yy = np.meshgrid(xs, ys)
    u = flow[yy, xx, 0]
    v = flow[yy, xx, 1]
    mag = np.sqrt(u * u + v * v)
    keep = mag > min_mag
    if color_by_dir:
        ang = np.degrees(np.arctan2(v, u)) % 360
        c = ang / 360.0
        if cmap is None:
            from matplotlib import colormaps
            cmap = colormaps['hsv']
        colors = cmap(c)
        ax.quiver(xx[keep], yy[keep], u[keep], v[keep], color=colors[keep],
                  angles='xy', scale_units='xy', scale=1.0 / scale,
                  width=0.0022, headwidth=3.5, headlength=4.2, headaxislength=3.6,
                  alpha=alpha, minlength=0.1)
    else:
        ax.quiver(xx[keep], yy[keep], u[keep], v[keep], color='yellow',
                  angles='xy', scale_units='xy', scale=1.0 / scale,
                  width=0.0022, headwidth=3.5, headlength=4.2, headaxislength=3.6,
                  alpha=alpha, minlength=0.1)
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def color_wheel_bgr(radius=60, size=140):
    """Small HSV colour wheel legend returning BGR image and centre."""
    img = np.zeros((size, size, 3), np.uint8)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = xx - size / 2
    dy = yy - size / 2
    mag = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    hsv = np.zeros((size, size, 3), np.uint8)
    hsv[..., 0] = ((ang / (2 * np.pi)) % 1.0 * 179).astype(np.uint8)
    hsv[..., 1] = 255
    hsv[..., 2] = np.where(mag <= radius, 255, 0).astype(np.uint8)
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)
    return bgr
