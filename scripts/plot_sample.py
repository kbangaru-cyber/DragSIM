"""Render one car: its surface mesh (model input) and its pressure and wall shear stress (ground truth).

Values live on the vertices; faces are split into triangles and colored by smooth (Gouraud)
interpolation between their corners. Three views: side, top, front three-quarter.

Usage: python -I plot_sample.py <car.npz> <out.png>
"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm

U = 30.0
Q = 0.5 * U**2  # dynamic pressure divided by density, m2/s2

VIEWS = {  # name: (direction from the car to the camera, screen-up hint)
    "Side": ((0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
    "Top": ((0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
    "Front three-quarter": ((-1.0, -1.2, 0.8), (0.0, 0.0, 1.0)),
}


def triangles(faces, sizes):
    """Split every face into a fan of triangles."""
    sizes = sizes.astype(np.int64)
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    out = []
    for j in range(1, int(sizes.max()) - 1):
        s = start[sizes > j + 1]
        out.append(np.stack([faces[s], faces[s + j], faces[s + j + 1]], axis=1))
    return np.concatenate(out)


def consistent(points, tri):
    """Flip the mirrored half if its triangles are wound the other way (a quirk of some source files)."""
    n = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    if abs(n[:, 1].sum()) > 1.0:
        flip = points[tri].mean(axis=1)[:, 1] < 0
        tri = tri.copy()
        tri[flip] = tri[flip][:, ::-1]
    return tri


def vertex_normals(points, tri):
    n = np.cross(points[tri[:, 1]] - points[tri[:, 0]], points[tri[:, 2]] - points[tri[:, 0]])
    vn = np.zeros_like(points)
    for k in range(3):
        np.add.at(vn, tri[:, k], n)
    return vn / (np.linalg.norm(vn, axis=1, keepdims=True) + 1e-12)


def camera(view):
    c, up = (np.array(v) / np.linalg.norm(v) for v in VIEWS[view])
    f = -c
    r = np.cross(f, up)
    r /= np.linalg.norm(r)
    return r, np.cross(r, f), f


def draw(ax, points, tri, values, cmap, norm, view):
    r, u, f = camera(view)
    x, y = points @ r, points @ u
    order = np.argsort(-(points @ f)[tri].mean(axis=1))  # far to near, nearest drawn last
    m = ax.tripcolor(x, y, tri[order], values, shading="gouraud", cmap=cmap, norm=norm, rasterized=True)
    ax.set_aspect("equal")
    ax.axis("off")
    return m


def main():
    path, out = sys.argv[1], sys.argv[2]
    car = os.path.splitext(os.path.basename(path))[0]
    with np.load(path) as z:
        points = z["points"].astype(np.float64)
        tri = consistent(points, triangles(z["faces"], z["face_sizes"]))
        cp = z["pressure"] / Q
        cf = np.linalg.norm(z["wall_shear_stress"], axis=1) / Q

    vn = vertex_normals(points, tri)
    light = np.array([-0.5, -1.0, 1.0]) / np.linalg.norm([-0.5, -1.0, 1.0])
    shade = 0.25 + 0.75 * np.abs(vn @ light)

    rdbu = plt.get_cmap("RdBu_r")
    cp_map = LinearSegmentedColormap.from_list(  # neutral gray midpoint so Cp near 0 stays visible on white
        "cp", [rdbu(0.0), rdbu(0.3), "#c8c8c8", rdbu(0.7), rdbu(1.0)])
    cf_map = LinearSegmentedColormap.from_list(  # one hue, starting light gray-violet, not white
        "cf", [plt.get_cmap("Purples")(t) for t in np.linspace(0.2, 1.0, 64)])
    cols = [
        ("Input: surface mesh", shade, "Greys_r", Normalize(0, 1.15), None),
        ("Ground truth: pressure coefficient Cp", cp, cp_map, TwoSlopeNorm(vmin=-1.5, vcenter=0.0, vmax=1.0),
         "Cp = p / (0.5 U²)   (clipped below -1.5)"),
        ("Ground truth: wall shear stress magnitude", cf, cf_map, Normalize(0, float(np.percentile(cf, 99))),
         "|τ| / (0.5 U²)   (scale ends at the 99th percentile)"),
    ]
    fig, axes = plt.subplots(len(VIEWS), len(cols), figsize=(19, 10.5),
                             gridspec_kw={"height_ratios": [1.0, 1.45, 1.35]})
    fig.subplots_adjust(left=0.05, right=0.99, top=0.9, bottom=0.1, wspace=0.03, hspace=0.06)
    for j, (title, values, cmap, norm, label) in enumerate(cols):
        for i, view in enumerate(VIEWS):
            m = draw(axes[i, j], points, tri, values, cmap, norm, view)
            if j == 0:
                axes[i, j].text(-0.02, 0.5, view, transform=axes[i, j].transAxes, rotation=90,
                                ha="right", va="center", fontsize=12, color="#333333")
        axes[0, j].set_title(title, fontsize=13, color="#222222", pad=10)
        if label:
            cb = fig.colorbar(m, ax=axes[:, j], orientation="horizontal", fraction=0.03, pad=0.03, shrink=0.8)
            cb.set_label(label, fontsize=10, color="#333333")
            cb.outline.set_visible(False)
    axes[0, 0].annotate("", xy=(0.2, 0.86), xytext=(0.0, 0.86), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="->", color="#333333", lw=1.5))
    axes[0, 0].text(0.0, 0.9, "wind 30 m/s", transform=axes[0, 0].transAxes, ha="left", va="bottom",
                    fontsize=11, color="#333333")
    fig.suptitle(f"{car}: {len(points):,} vertices, {len(tri):,} triangles", fontsize=14, color="#222222")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.savefig(out, dpi=110, facecolor="white")
    print("saved", out)


if __name__ == "__main__":
    main()
