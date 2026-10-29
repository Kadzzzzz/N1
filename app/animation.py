"""Frames of the arm animations (mode shapes, hammer replay): display logic only.
Physics from n1 (via compute.py): modes, hammer response, arm_shape (linearised displacement
u(s) = J_s alpha of every point of the links, drawn as in FE post-processing)."""
import numpy as np

from n1.kinematics import arm_shape

from . import compute

FPS = 30                 # animation frames per second (periodic callback ~33 ms)
AUTO_SWING = 0.2         # rad: largest joint swing of an 'Auto x1' display (first_figures F02)
N_PER_LINK = 41          # points per link (contour and probe resolution)
REAL_RATIO_CYCLES = 4    # mode-1 cycles precomputed when modes 1+2 run at their real ratio


def mode_eta(n_frames, mode, ratio=1.0, phase=0.0, real_ratio=False, f=None):
    """Display waveform of the modal coordinates, unit amplitudes, eta (2, N).
    mode 1 or 2: eta_r = cos(2 pi k / n_frames). mode 3 (= 1 + 2): mode 2 with amplitude ratio
    and relative phase [rad], at the same display rate or at the real ratio f2 / f1."""
    n = n_frames * (REAL_RATIO_CYCLES if mode == 3 and real_ratio else 1)
    th = 2 * np.pi * np.arange(n) / n_frames
    eta = np.zeros((2, n))
    if mode in (1, 3):
        eta[0] = np.cos(th)
    if mode == 2:
        eta[1] = np.cos(th)
    if mode == 3:
        th2 = th * f[1] / f[0] if real_ratio else th
        eta[1] = ratio * np.cos(th2 + phase)
    return eta


def shape(p, q, alpha):
    """arm_shape for a time history alpha (2, N)."""
    return arm_shape(np.array(q), p, alpha, n=N_PER_LINK)


def auto_scale(alpha, multiplier):
    """Display factor so that the largest joint swing is AUTO_SWING x multiplier."""
    peak = np.abs(alpha).max()
    return AUTO_SWING * multiplier / peak if peak > 0 else 1.0


def frames(geom, scale, unit):
    """Per-frame drawing arrays from arm_shape output.
    geom: xy (np, 2), disp (np, 2, N) [m]; scale: display factor on disp; unit: factor turning
    |disp| into the colour-bar unit (1e3 for mm, 1 / max for normalised).
    Returns dict of arrays (N, n_seg) for the segments, (N, 3) joints, (N,) TCP, plus the
    colour range and the location of the maximum."""
    xy, disp = geom["xy"], geom["disp"]
    pts = xy[:, :, None] + scale * disp                         # (np, 2, N)
    mag = unit * np.linalg.norm(disp, axis=1)                   # (np, N)
    n = N_PER_LINK
    i0 = np.r_[np.arange(0, n - 1), np.arange(n, 2 * n - 1)]    # segment starts, both links
    joints = [0, n - 1, 2 * n - 1]
    imax, kmax = np.unravel_index(np.argmax(mag), mag.shape)
    return {"x0": pts[i0, 0].T, "y0": pts[i0, 1].T, "x1": pts[i0 + 1, 0].T,
            "y1": pts[i0 + 1, 1].T, "mag": (0.5 * (mag[i0] + mag[i0 + 1])).T,
            "jx": pts[joints, 0].T, "jy": pts[joints, 1].T,
            "pts_x": pts[:, 0].T, "pts_y": pts[:, 1].T,
            "max": float(mag.max()), "imax": int(imax), "xy0": xy, "n": pts.shape[2]}


def moving_frames(p, q_ref, alpha, amplification, n_per_link=N_PER_LINK):
    """Frames of a motion: rigid reference arm at q_ref(t) (2, N) and deviation alpha(t) (2, N)
    [rad] drawn linearised about it, x amplification. Colour = true |u| [mm]. Same keys as
    frames(), plus the reference arm ref_x, ref_y (N, np)."""
    N = q_ref.shape[1]
    xy = np.empty((2 * n_per_link, 2, N))
    disp = np.empty((2 * n_per_link, 2, N))
    for k in range(N):
        g = arm_shape(q_ref[:, k], p, alpha[:, k], n=n_per_link)
        xy[:, :, k], disp[:, :, k] = g["xy"], g["disp"]
    pts = xy + amplification * disp
    mag = 1e3 * np.linalg.norm(disp, axis=1)
    n = n_per_link
    i0 = np.r_[np.arange(0, n - 1), np.arange(n, 2 * n - 1)]
    joints = [0, n - 1, 2 * n - 1]
    imax, kmax = np.unravel_index(np.argmax(mag), mag.shape)
    return {"x0": pts[i0, 0].T, "y0": pts[i0, 1].T, "x1": pts[i0 + 1, 0].T,
            "y1": pts[i0 + 1, 1].T, "mag": (0.5 * (mag[i0] + mag[i0 + 1])).T,
            "jx": pts[joints, 0].T, "jy": pts[joints, 1].T, "pts_x": pts[:, 0].T,
            "pts_y": pts[:, 1].T, "ref_x": xy[:, 0].T, "ref_y": xy[:, 1].T,
            "max": float(mag.max()), "imax": int(imax), "xy0": xy[:, :, kmax], "n": N}
