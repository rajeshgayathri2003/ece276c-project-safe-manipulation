"""Check (or re-fit) the bounding spheres against the Panda's collision meshes.

    python scripts/check_sphere_coverage.py          # report coverage of SPHERES
    python scripts/check_sphere_coverage.py --fit    # print a freshly fitted SPHERES dict

Coverage is checked in each link's own frame: every sampled point of a link's
collision surface must lie inside one of that link's spheres. Because the
spheres move rigidly with their link, this holds for every joint configuration.
Fitting: k-means on the surface samples, then each radius is grown to the
farthest assigned sample plus a margin.
"""

import argparse

import numpy as np

from safe_manipulation.robot.bounding_spheres import SPHERES
from safe_manipulation.robot.collision_meshes import surface_points
from safe_manipulation.robot.panda_kinematics import SPHERE_LINKS

# Spheres per link: more where the link is long, fewer where it is compact.
N_SPHERES = {
    "panda_link1": 3, "panda_link2": 3, "panda_link3": 3, "panda_link4": 3,
    "panda_link5": 4, "panda_link6": 3, "panda_link7": 2, "panda_hand": 4,
}


def fit_link(pts: np.ndarray, k: int, margin: float, iters: int = 100) -> list:
    # Initialise along the principal axis so the result is deterministic.
    mean = pts.mean(0)
    axis = np.linalg.svd(pts - mean, full_matrices=False)[2][0]
    proj = (pts - mean) @ axis
    centers = mean + np.quantile(proj, (np.arange(k) + 0.5) / k)[:, None] * axis
    for _ in range(iters):
        assign = np.linalg.norm(pts[:, None] - centers[None], axis=2).argmin(1)
        centers = np.array([pts[assign == j].mean(0) for j in range(k)])
    assign = np.linalg.norm(pts[:, None] - centers[None], axis=2).argmin(1)
    radii = [np.linalg.norm(pts[assign == j] - centers[j], axis=1).max() + margin for j in range(k)]
    return [(tuple(np.round(c, 4)), round(float(r), 4)) for c, r in zip(centers, radii)]


def coverage(link: str, spheres: list, pts: np.ndarray) -> tuple[float, float]:
    """(fraction of points covered, worst uncovered depth in metres)."""
    c = np.array([s[0] for s in spheres])
    r = np.array([s[1] for s in spheres])
    excess = (np.linalg.norm(pts[:, None] - c[None], axis=2) - r).min(1)
    return float((excess <= 0).mean()), float(max(excess.max(), 0.0))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--fit", action="store_true", help="fit new spheres and print them")
    ap.add_argument("--margin", type=float, default=0.005, help="radius margin for --fit [m]")
    args = ap.parse_args()

    spheres = SPHERES
    if args.fit:
        spheres = {l: fit_link(surface_points(l, seed=1), N_SPHERES[l], args.margin) for l in SPHERE_LINKS}
        print("SPHERES = {")
        for link, s in spheres.items():
            print(f'    "{link}": [')
            for c, r in s:
                print(f"        (({c[0]}, {c[1]}, {c[2]}), {r}),")
            print("    ],")
        print("}\n")

    # Check against a different sample than the one used for fitting.
    print(f"{'link':<13} {'spheres':>7} {'covered':>9} {'worst gap [mm]':>15}")
    for link in SPHERE_LINKS:
        frac, gap = coverage(link, spheres[link], surface_points(link, n=50000, seed=7))
        print(f"{link:<13} {len(spheres[link]):>7} {frac:>9.4%} {gap * 1e3:>15.2f}")


if __name__ == "__main__":
    main()
