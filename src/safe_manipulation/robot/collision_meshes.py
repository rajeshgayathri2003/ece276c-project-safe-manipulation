"""Surface samples of the Panda's PyBullet collision meshes, in each link's frame.

Used to fit and verify the bounding spheres. The gripper (hand + both closed
fingers) is expressed in the `panda_hand` frame, since the fingers are fixed
while the gripper is held closed.
"""

from __future__ import annotations

import os

import numpy as np
import pybullet_data

MESH_DIR = os.path.join(pybullet_data.getDataPath(), "franka_panda", "meshes", "collision")
FINGER_OFFSET_Z = 0.0584  # finger joint origin in the hand frame (URDF)


def _load_obj(path: str) -> tuple[np.ndarray, np.ndarray]:
    verts, faces = [], []
    with open(path) as f:
        for line in f:
            if line.startswith("v "):
                verts.append([float(x) for x in line.split()[1:4]])
            elif line.startswith("f "):
                idx = [int(tok.split("/")[0]) - 1 for tok in line.split()[1:]]
                faces += [[idx[0], idx[i], idx[i + 1]] for i in range(1, len(idx) - 1)]
    return np.array(verts), np.array(faces)


def _sample_surface(verts: np.ndarray, faces: np.ndarray, n: int, rng) -> np.ndarray:
    """Area-weighted uniform samples on the triangles, plus all vertices."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    area = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    tri = rng.choice(len(faces), size=n, p=area / area.sum())
    u, v = rng.random(n), rng.random(n)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[tri] + u[:, None] * (b[tri] - a[tri]) + v[:, None] * (c[tri] - a[tri])
    return np.vstack([verts, pts])


def surface_points(link: str, n: int = 20000, seed: int = 0) -> np.ndarray:
    """(P, 3) surface points of `link`'s collision geometry in that link's frame."""
    rng = np.random.default_rng(seed)
    if link != "panda_hand":
        name = link.replace("panda_", "")
        return _sample_surface(*_load_obj(os.path.join(MESH_DIR, f"{name}.obj")), n, rng)
    hand = _sample_surface(*_load_obj(os.path.join(MESH_DIR, "hand.obj")), n, rng)
    finger = _sample_surface(*_load_obj(os.path.join(MESH_DIR, "finger.obj")), n // 4, rng)
    left = finger + [0.0, 0.0, FINGER_OFFSET_Z]
    right = finger * [-1.0, -1.0, 1.0] + [0.0, 0.0, FINGER_OFFSET_Z]  # rotated pi about z
    return np.vstack([hand, left, right])
