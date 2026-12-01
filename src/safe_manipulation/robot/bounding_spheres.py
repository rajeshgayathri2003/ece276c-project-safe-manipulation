"""Overlapping bounding spheres covering the Panda links and closed gripper.

Each sphere is fixed in a link frame: (center in link frame [m], radius [m]).
The values below were fitted to PyBullet's collision meshes by
`scripts/check_sphere_coverage.py --fit`; rerun that script (without --fit)
to verify coverage after any change. link0 is omitted: it is fixed to the
world, so no command can change its clearance (it is still checked in evaluation).
"""

from __future__ import annotations

import casadi as ca
import numpy as np

from .panda_kinematics import PandaKinematics

SPHERES: dict[str, list[tuple[tuple[float, float, float], float]]] = {
    "panda_link1": [
        ((0.0015, -0.061, 0.0132), 0.0921),
        ((-0.0008, -0.0265, -0.0726), 0.0916),
        ((0.001, -0.0002, -0.1629), 0.0865),
    ],
    "panda_link2": [
        ((0.0014, 0.0128, 0.0627), 0.0927),
        ((-0.0016, -0.0724, 0.0278), 0.0929),
        ((0.0005, -0.1638, -0.0003), 0.0871),
    ],
    "panda_link3": [
        ((0.0848, 0.0418, 0.0132), 0.0941),
        ((0.0517, 0.0453, -0.0748), 0.0943),
        ((-0.0104, -0.013, -0.0751), 0.0943),
    ],
    "panda_link4": [
        ((0.0038, -0.0125, 0.0443), 0.0953),
        ((-0.031, 0.0795, 0.0415), 0.0957),
        ((-0.095, 0.0744, -0.0124), 0.0957),
    ],
    "panda_link5": [
        ((0.0006, 0.0731, 0.005), 0.0919),
        ((-0.0001, 0.0015, -0.0914), 0.0923),
        ((-0.0003, 0.079, -0.1354), 0.0921),
        ((-0.0005, -0.0012, -0.2272), 0.0915),
    ],
    "panda_link6": [
        ((0.0838, 0.0542, 0.0007), 0.0711),
        ((0.0827, -0.0324, -0.0003), 0.072),
        ((-0.0023, 0.0029, 0.0179), 0.0722),
    ],
    "panda_link7": [
        ((-0.0106, -0.0111, 0.0772), 0.0635),
        ((0.037, 0.0373, 0.0812), 0.0635),
    ],
    "panda_hand": [
        ((-0.0003, -0.0745, 0.0259), 0.0612),
        ((0.0005, -0.0029, 0.001), 0.0612),
        ((-0.0, -0.0003, 0.0774), 0.057),
        ((0.0001, 0.071, 0.0275), 0.0581),
    ],
}


class BoundingSpheres:
    """World-frame sphere centers p_i(q) and radii r_i for all bounding spheres."""

    def __init__(self, kin: PandaKinematics, spheres: dict = None, inflate: float = 0.0):
        spheres = SPHERES if spheres is None else spheres
        q = ca.SX.sym("q", 7)
        centers, radii, self.link_of = [], [], []
        for link, link_spheres in spheres.items():
            T = kin.link_transform(link, q)
            for c, r in link_spheres:
                centers.append(T[:3, :3] @ ca.DM(c) + T[:3, 3])
                radii.append(r + inflate)
                self.link_of.append(link)
        self.radii = np.array(radii)
        self.num = len(radii)
        self._centers = ca.Function("sphere_centers", [q], [ca.horzcat(*centers)])

    def centers(self, q):
        """(3, M) world-frame sphere centers (numeric DM or symbolic)."""
        return self._centers(q)
