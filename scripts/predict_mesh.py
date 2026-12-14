"""Predict surface pressure and wall shear stress on any closed mesh with the trained TripoSG-latent decoder.

The mesh is placed the way the DrivAerNet++ cars are: flow along +x, ground at z = 0, centred at y = 0, its front
at the cars' front bumper position, and scaled uniformly to fit a car's envelope (length <= 4.6 m, width <= 2.0 m,
height <= 1.4 m). It is then encoded with the frozen TripoSG encoder (same 204,800-point sampling and box as the
cars) and the decoder predicts Cp and Cf at every vertex.

A mesh like this has no CFD ground truth and is far outside the training data (cars only), so the output shows
what the car-trained model does on a new shape, not how accurate it is.

Usage (TripoSG conda env):
  python -I predict_mesh.py <run_dir> <mesh file> <out.npz> [--yaw DEG]
  --yaw turns the mesh about the vertical (z) axis first, so that its front faces -x (into the wind).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import trimesh

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script folder off the path
from encode_triposg import NUM_POINTS, encode_one, load_vae
from train_triposg_decoder import Decoder, Q, load_box, target_stats

ENVELOPE = np.array([4.6, 2.0, 1.4])  # typical car length, width, height (m)
CAR_FRONT_X = -0.843                  # front bumper x of the cars


def place(P, yaw_deg):
    a = np.radians(yaw_deg)
    Rz = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])
    P = P @ Rz.T
    lo, hi = P.min(0), P.max(0)
    s = (ENVELOPE / (hi - lo)).min()
    P = (P - [lo[0], (lo[1] + hi[1]) / 2, lo[2]]) * s + [CAR_FRONT_X, 0, 0]
    return P, s


def surface_sample(P, tri, box, seed=0):
    """Area-weighted points and outward normals, as encode_triposg.surface_sample does for the cars."""
    a, b, c = P[tri[:, 0]], P[tri[:, 1]], P[tri[:, 2]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    rng = np.random.default_rng(seed)
    t = rng.choice(len(area), NUM_POINTS, p=area / area.sum())
    u, v = rng.random(NUM_POINTS), rng.random(NUM_POINTS)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])
    nrm = cr[t] / np.maximum(np.linalg.norm(cr[t], axis=1, keepdims=True), 1e-20)
    pts = ((pts - box["center"]) * box["scale"]) @ box["R"].T
    return np.concatenate([pts, nrm @ box["R"].T], 1).astype(np.float32)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("mesh")
    ap.add_argument("out")
    ap.add_argument("--yaw", type=float, default=0.0)
    args = ap.parse_args()

    t0 = time.time()
    m = trimesh.load(args.mesh, process=True)
    if not m.is_winding_consistent or m.volume < 0:
        trimesh.repair.fix_normals(m)
    assert m.is_winding_consistent and m.volume > 0, "could not orient the faces outward"
    P, s = place(np.asarray(m.vertices, np.float64), args.yaw)
    tri = np.asarray(m.faces, np.int64)
    box = load_box()
    x = (((P - box["center"]) * box["scale"]) @ box["R"].T).astype(np.float32)
    assert np.abs(x).max() <= 1.0, "placed mesh leaves the encoder box"
    print(f"{len(P):,} vertices, {len(tri):,} triangles, scale {s:.3f}, size {np.ptp(P, 0).round(2)} m, "
          f"{time.time() - t0:.0f} s", flush=True)

    vae = load_vae("cuda")
    pts = torch.as_tensor(surface_sample(P, tri, box))[None].to("cuda", dtype=torch.float16)
    lat, _, txyz = encode_one(vae, pts)
    del vae
    ck = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cuda", weights_only=False)
    model = Decoder(ck["config"]).cuda().eval()
    model.load_state_dict(ck["model"])
    mean, std = target_stats()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = model.tokens(lat.half().float()[None], txyz[None])  # latents are stored as fp16 for the cars too
        xs = torch.as_tensor(x).cuda()
        pred = torch.cat([model.query(t, xs[None, i:i + 65536])[0].float() for i in range(0, len(xs), 65536)])
    pred = pred.cpu().numpy() * std + mean
    np.savez_compressed(args.out, points=P.astype(np.float32), tri=tri.astype(np.int32), cp=pred[:, 0].astype(np.float32),
                        cf=pred[:, 1:].astype(np.float32))
    cp = pred[:, 0]
    # plausibility only: on a blunt body Cp is near 1 where the surface faces the wind and negative elsewhere
    vn = np.asarray(trimesh.Trimesh(P, tri, process=False).vertex_normals)
    facing = -vn[:, 0]
    info = {"mesh": args.mesh, "yaw_deg": args.yaw, "scale": s, "size_m": np.ptp(P, 0).round(3).tolist(),
            "vertices": len(P), "cp_percentiles_1_50_99": np.percentile(cp, [1, 50, 99]).round(3).tolist(),
            "mean_cp_facing_wind": float(cp[facing > 0.9].mean()), "mean_cp_facing_away": float(cp[facing < -0.9].mean()),
            "mean_cp_side_on": float(cp[np.abs(facing) < 0.1].mean()), "seconds": round(time.time() - t0, 1)}
    json.dump(info, open(os.path.splitext(args.out)[0] + ".json", "w"), indent=2)
    print(json.dumps(info, indent=2), flush=True)


if __name__ == "__main__":
    main()
