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


def _link_geometry(q, p: ArmParams, link: int, s):
    """Checks (link, s) and returns s as an array, the link length and the angles q1, q1 + q2."""
    if link not in (1, 2):
        raise ValueError(f"link must be 1 or 2 (got {link!r})")
    length = p.l1 if link == 1 else p.l2
    s = np.asarray(s, dtype=float)
    if np.any(s < 0.0) or np.any(s > length * (1 + 1e-12)):
        raise ValueError(f"s must lie in [0, l{link}] = [0, {length:g}] m")
    return s, length, q[0], q[0] + q[1]


def point_on_link(q, p: ArmParams, link: int, s):
    """Position of the point at distance s [m] from the origin of link 1 (joint A) or link 2
    (joint B), rigid geometry:
        link 1:  r = s (cos q1, sin q1)
        link 2:  r = l1 (cos q1, sin q1) + s (cos(q1 + q2), sin(q1 + q2))
    s scalar -> (2,); s array (n,) -> (n, 2) [m]. link 2, s = l2 is the TCP (tcp_position)."""
    s, _, q1, q12 = _link_geometry(q, p, link, s)
    if link == 1:
        x, y = s * np.cos(q1), s * np.sin(q1)
    else:
        x = p.l1 * np.cos(q1) + s * np.cos(q12)
        y = p.l1 * np.sin(q1) + s * np.sin(q12)
    return np.stack([x, y], axis=-1)


def point_on_link_jacobian(q, p: ArmParams, link: int, s):
    """d r / d q of point_on_link [m/rad]:
        link 1:  [[-s sin q1, 0], [s cos q1, 0]]
        link 2:  [[-l1 sin q1 - s sin q12, -s sin q12], [l1 cos q1 + s cos q12, s cos q12]]
    s scalar -> (2, 2); s array (n,) -> (n, 2, 2). link 2, s = l2 is tcp_jacobian."""
    s, _, q1, q12 = _link_geometry(q, p, link, s)
    zero = np.zeros_like(s)
    if link == 1:
        J = [[-s * np.sin(q1), zero], [s * np.cos(q1), zero]]
    else:
        J = [[-p.l1 * np.sin(q1) - s * np.sin(q12), -s * np.sin(q12)],
             [p.l1 * np.cos(q1) + s * np.cos(q12), s * np.cos(q12)]]
    return np.moveaxis(np.array(J), (0, 1), (-2, -1))


def arm_shape(q, p: ArmParams, alpha=None, n: int = 21):
    """Geometry to draw: n points per link and their linearised displacement for a joint
    vibration alpha (2,) [rad] (real, or complex for a harmonic response), or a time history
    alpha (2, N):
        u(s) = J_s(q) alpha     (J_s = point_on_link_jacobian)
    Returns a dict of arrays, 2n rows: link (1 or 2), s [m], xy (2n, 2) [m], disp (2n, 2) or
    (2n, 2, N) [m] (zeros if alpha is None). Generic 'beam mesh' format: points + displacements."""
    links, ss, xy, disp = [], [], [], []
    for link, length in ((1, p.l1), (2, p.l2)):
        s = np.linspace(0.0, length, n)
        links.append(np.full(n, link))
        ss.append(s)
        xy.append(point_on_link(q, p, link, s))
        if alpha is None:
            disp.append(np.zeros((n, 2)))
        else:
            disp.append(point_on_link_jacobian(q, p, link, s) @ np.asarray(alpha))
    return {"link": np.concatenate(links), "s": np.concatenate(ss),
            "xy": np.vstack(xy), "disp": np.vstack(disp)}
