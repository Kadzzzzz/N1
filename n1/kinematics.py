"""Inverse kinematics of the planar two-link N1 arm (link-side angles, rigid geometry).

Forward kinematics: dynamics.tcp_position. Used to choose a pose by its TCP position
(Cartesian maps, dragging the TCP in the interface, Cartesian paths).
"""
import numpy as np

from n1.params import ArmParams


def inverse_kinematics(xy, p: ArmParams, elbow_up: bool = True):
    """Joint angles q = (q1, q2) placing the TCP at xy = (x, y) [m].
        c2 = (x^2 + y^2 - l1^2 - l2^2) / (2 l1 l2),   q2 = +/- acos(c2),
        q1 = atan2(y, x) - atan2(l2 sin q2, l1 + l2 cos q2)
    elbow_up=True -> q2 <= 0 (elbow above the line A-TCP for a TCP in front of the base),
    elbow_up=False -> q2 >= 0.
    Returns (q, reachable). Outside the reachable annulus |l1 - l2| <= r <= l1 + l2, the TCP is
    moved radially to the nearest reachable point and reachable = False."""
    x, y = float(xy[0]), float(xy[1])
    r = np.hypot(x, y)
    r_min, r_max = abs(p.l1 - p.l2), p.l1 + p.l2
    reachable = r_min <= r <= r_max
    if not reachable:
        r_new = min(max(r, r_min), r_max)
        if r == 0.0:
            x, y = r_new, 0.0
        else:
            x, y = x * r_new / r, y * r_new / r
    c2 = (x * x + y * y - p.l1 ** 2 - p.l2 ** 2) / (2 * p.l1 * p.l2)
    q2 = np.arccos(np.clip(c2, -1.0, 1.0))
    if elbow_up:
        q2 = -q2
    q1 = np.arctan2(y, x) - np.arctan2(p.l2 * np.sin(q2), p.l1 + p.l2 * np.cos(q2))
    return np.array([q1, q2]), reachable
