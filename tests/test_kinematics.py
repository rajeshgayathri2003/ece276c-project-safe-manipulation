"""Kinematics and bounding spheres vs PyBullet's model of the Panda."""

import numpy as np
import pybullet as p
import pytest

from safe_manipulation.robot.bounding_spheres import SPHERES, BoundingSpheres
from safe_manipulation.robot.collision_meshes import surface_points
from safe_manipulation.robot.panda_kinematics import (
    ARM_JOINTS, EE_LINK, SPHERE_LINKS, URDF_PATH, PandaKinematics,
)


@pytest.fixture(scope="module")
def kin():
    return PandaKinematics()


@pytest.fixture(scope="module")
def bullet():
    cid = p.connect(p.DIRECT)
    rid = p.loadURDF(URDF_PATH, useFixedBase=True, physicsClientId=cid)
    info = [p.getJointInfo(rid, j, physicsClientId=cid) for j in range(p.getNumJoints(rid, physicsClientId=cid))]
    joints = [next(i[0] for i in info if i[1].decode() == n) for n in ARM_JOINTS]
    links = {i[12].decode(): i[0] for i in info}
    yield cid, rid, joints, links
    p.disconnect(cid)


def test_fk_matches_pybullet(kin, bullet):
    cid, rid, joints, links = bullet
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.uniform(kin.q_lower, kin.q_upper)
        for j, qi in zip(joints, q):
            p.resetJointState(rid, j, qi, physicsClientId=cid)
        for name in SPHERE_LINKS:
            s = p.getLinkState(rid, links[name], computeForwardKinematics=True, physicsClientId=cid)
            T = np.array(kin.link_transform(name, q))
            np.testing.assert_allclose(T[:3, 3], s[4], atol=1e-6)
            np.testing.assert_allclose(T[:3, :3], np.reshape(p.getMatrixFromQuaternion(s[5]), (3, 3)), atol=1e-6)
        s = p.getLinkState(rid, links[EE_LINK], computeForwardKinematics=True, physicsClientId=cid)
        np.testing.assert_allclose(np.array(kin.ee_position(q)).ravel(), s[4], atol=1e-6)


def test_joint_limits_from_urdf(kin):
    assert np.all(kin.q_lower < kin.q_upper)
    assert kin.q_upper[3] == 0.0  # joint 4 is always bent
    assert np.all(kin.qd_max > 0)


@pytest.mark.parametrize("link", SPHERE_LINKS)
def test_spheres_cover_collision_mesh(link):
    pts = surface_points(link, n=20000, seed=123)
    c = np.array([s[0] for s in SPHERES[link]])
    r = np.array([s[1] for s in SPHERES[link]])
    excess = (np.linalg.norm(pts[:, None] - c[None], axis=2) - r).min(1)
    assert excess.max() <= 0.0, f"{link}: point {excess.max() * 1e3:.2f} mm outside the spheres"


def test_sphere_centers_follow_links(kin):
    spheres = BoundingSpheres(kin)
    q = np.array([0.3, -0.5, 0.2, -2.0, 0.1, 1.5, 0.4])
    centers = np.array(spheres.centers(q))
    i = 0
    for link in SPHERES:
        T = np.array(kin.link_transform(link, q))
        for c, _ in SPHERES[link]:
            np.testing.assert_allclose(centers[:, i], T[:3, :3] @ c + T[:3, 3], atol=1e-9)
            i += 1
    assert i == spheres.num
