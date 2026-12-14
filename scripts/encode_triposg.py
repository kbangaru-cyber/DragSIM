"""Encode every car with the frozen TripoSG VAE encoder (2,048 tokens x 64 latent channels).

Input per car: 204,800 points sampled evenly over the surface (area-weighted, fan-triangulated faces)
with outward unit normals, as in TripoSG's own scripts/inference_vae.py. All cars share one transform
into TripoSG's [-1, 1] box (so size differences between cars are kept); the frame can be the car's own
(z up) or TripoSG's (y up, front towards +z).

Output per car <out>/<car_id>.npz: mean, logvar (float16, 2048 x 64; the posterior of the latent the
TripoSG generator works in), token_xyz (float32, 2048 x 3, token positions in the box), plus
<out>/encode_info.json with every setting. Finished cars are skipped, so a stopped run resumes.

Usage (TripoSG conda env):
  python -I encode_triposg.py encode <car_dir> <out_dir> [--frame yup|raw] [--ids a,b,c] [--workers N]
  python -I encode_triposg.py check  <car_dir> <out_dir> --ids a,b,c     (decode back, surface distance)
"""
import argparse
import glob
import json
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch_cluster

TRIPOSG_CODE = "F:/STUDIO.COMPUTE/Physics_informed_GD/TripoSG"
TRIPOSG_WEIGHTS = "F:/STUDIO.COMPUTE/Physics_informed_GD/pretrained_weights/TripoSG"
NUM_POINTS = 204800
NUM_TOKENS = 2048
HALF_SPAN = 0.95  # the longest car axis over the whole dataset maps to [-0.95, 0.95]
FRAMES = {"raw": np.eye(3), "yup": np.array([[0.0, -1.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]])}  # (x,y,z) -> (-y, z, -x)


def load_vae(device):
    sys.path.insert(0, TRIPOSG_CODE)
    import triposg.models.autoencoders.autoencoder_kl_triposg as ak
    ak.fps = torch_cluster.fps  # the TripoSG copy has its torch_cluster import commented out
    from triposg.models.autoencoders import TripoSGVAEModel
    return TripoSGVAEModel.from_pretrained(TRIPOSG_WEIGHTS, subfolder="vae").to(device, dtype=torch.float16).eval()


def car_files(car_dir, ids):
    if ids:
        return [os.path.join(car_dir, c + ".npz") for c in ids.split(",")]
    return sorted(f for f in glob.glob(os.path.join(car_dir, "*.npz")) if not f.endswith(".tmp.npz"))


def global_box(files):
    from concurrent.futures import ThreadPoolExecutor
    def mm(f):
        with np.load(f) as z:
            p = z["points"]
        return p.min(0), p.max(0)
    with ThreadPoolExecutor(12) as ex:
        r = list(ex.map(mm, files))
    return np.min([a for a, _ in r], 0), np.max([b for _, b in r], 0)


def surface_sample(path, center, scale, R):
    """Area-weighted surface points and outward unit normals in the TripoSG box (fixed seed per car)."""
    car_id = os.path.splitext(os.path.basename(path))[0]
    with np.load(path) as z:
        P = z["points"].astype(np.float64)
        f = z["faces"].astype(np.int64)
        s = z["face_sizes"].astype(np.int64)
    return car_id, surface_points(P, f, s, np.random.default_rng(zlib.crc32(car_id.encode())), center, scale, R)


def surface_points(P, f, s, rng, center, scale, R):
    """NUM_POINTS area-weighted points on the fan-triangulated faces, with outward face normals, in the box."""
    st = np.concatenate([[0], np.cumsum(s)[:-1]])
    k = s - 2  # fan triangles per face
    fi = np.repeat(np.arange(len(s)), k)
    j = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + 1
    a, b, c = P[f[st[fi]]], P[f[st[fi] + j]], P[f[st[fi] + j + 1]]
    cr = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(cr, axis=1)
    t = rng.choice(len(area), NUM_POINTS, p=area / area.sum())
    u, v = rng.random(NUM_POINTS), rng.random(NUM_POINTS)
    flip = u + v > 1
    u[flip], v[flip] = 1 - u[flip], 1 - v[flip]
    pts = a[t] + u[:, None] * (b[t] - a[t]) + v[:, None] * (c[t] - a[t])
    nrm = cr[t] / np.linalg.norm(cr[t], axis=1, keepdims=True)
    pts = ((pts - center) * scale) @ R.T
    nrm = nrm @ R.T
    return np.concatenate([pts, nrm], 1).astype(np.float32)


class SurfaceSet(torch.utils.data.Dataset):
    def __init__(self, files, center, scale, R):
        self.files, self.center, self.scale, self.R = files, center, scale, R

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        return surface_sample(self.files[i], self.center, self.scale, self.R)


@torch.no_grad()
def encode_one(vae, x, seed=0):
    """Same steps as TripoSGVAEModel._encode, also returning the token positions."""
    pc = vae.config.in_channels
    x_kv = torch.cat([vae.embedder(x[..., :pc]), x[..., pc:]], dim=-1)
    sx = vae._sample_features(x, NUM_TOKENS, seed)
    x_q = torch.cat([vae.embedder(sx[..., :pc]), sx[..., pc:]], dim=-1)
    h = vae.quant(vae.encoder(x_q, x_kv))
    mean, logvar = h.float().chunk(2, dim=-1)
    return mean[0], logvar[0], sx[0, :, :3].float()


def cmd_encode(args):
    files = car_files(args.car_dir, args.ids)
    os.makedirs(args.out_dir, exist_ok=True)
    info_path = os.path.join(args.out_dir, "encode_info.json")
    if os.path.exists(info_path):
        info = json.load(open(info_path))
        assert info["frame"] == args.frame, "frame differs from the existing run in this folder"
    else:
        lo, hi = global_box(car_files(args.car_dir, None))
        info = {"num_points": NUM_POINTS, "num_tokens": NUM_TOKENS, "frame": args.frame, "frame_matrix": FRAMES[args.frame].tolist(),
                "center": ((lo + hi) / 2).tolist(), "scale": float(2 * HALF_SPAN / (hi - lo).max()),
                "global_min": lo.tolist(), "global_max": hi.tolist(), "fps_seed": 0, "dtype": "float16",
                "weights": TRIPOSG_WEIGHTS, "transform": "box = ((xyz - center) * scale) @ frame_matrix.T",
                "sampling": "area-weighted points on fan-triangulated faces, outward face normals, seed = crc32(car_id)"}
        json.dump(info, open(info_path, "w"), indent=2)
    center, scale, R = np.array(info["center"]), info["scale"], np.array(info["frame_matrix"])
    todo = [f for f in files if not os.path.exists(os.path.join(args.out_dir, os.path.basename(f)))]
    print(f"{len(files)} cars, {len(files) - len(todo)} already done, frame={args.frame}", flush=True)
    if not todo:
        return

    dl = torch.utils.data.DataLoader(SurfaceSet(todo, center, scale, R), batch_size=None, num_workers=args.workers, prefetch_factor=2 if args.workers else None)
    vae = load_vae("cuda")
    t0 = time.time()
    for n, (car_id, x) in enumerate(dl, 1):
        x = torch.as_tensor(x).unsqueeze(0).to("cuda", dtype=torch.float16)
        mean, logvar, txyz = encode_one(vae, x)
        out = {"mean": mean.half().cpu().numpy(), "logvar": logvar.half().cpu().numpy(), "token_xyz": txyz.cpu().numpy()}
        assert np.isfinite(out["mean"]).all() and np.isfinite(out["logvar"]).all(), car_id
        tmp = os.path.join(args.out_dir, car_id + ".tmp.npz")
        np.savez(tmp, **out)
        os.replace(tmp, os.path.join(args.out_dir, car_id + ".npz"))
        if n % 250 == 0 or n == len(todo):
            el = time.time() - t0
            print(f"{n}/{len(todo)} cars, {el:.0f} s, {el / n:.2f} s per car, GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)


@torch.no_grad()
def cmd_check(args):
    """Decode each latent at the car's own vertices and at +-h along the normal; the zero crossing of the
    decoded field gives the distance between the reconstructed and the real surface."""
    info = json.load(open(os.path.join(args.out_dir, "encode_info.json")))
    center, scale, R = np.array(info["center"]), info["scale"], np.array(info["frame_matrix"])
    vae = load_vae("cuda")
    h = 0.005 * scale  # 5 mm
    for path in car_files(args.car_dir, args.ids):
        car_id = os.path.splitext(os.path.basename(path))[0]
        with np.load(os.path.join(args.out_dir, car_id + ".npz")) as z:
            mean = torch.as_tensor(z["mean"]).unsqueeze(0).to("cuda", dtype=torch.float16)
        _, x = surface_sample(path, center, scale, R)
        rng = np.random.default_rng(1)
        x = x[rng.choice(len(x), 60000, replace=False)]
        p, n = x[:, :3], x[:, 3:]
        q = np.concatenate([p, p + h * n, p - h * n]).astype(np.float32)
        sdf = vae.decode(mean, sampled_points=torch.as_tensor(q).unsqueeze(0).cuda()).sample.float().cpu().numpy().reshape(3, -1)
        s0, sp, sm = sdf
        slope = (sp - sm) / (2 * h)
        d = np.abs(s0 / np.where(np.abs(slope) > 1e-6, slope, np.nan)) / scale * 1000  # mm
        ok = np.sign(sp) != np.sign(sm)
        print(f"{car_id}: surface distance median {np.nanmedian(d):.2f} mm, 90% {np.nanpercentile(d, 90):.2f} mm, "
              f"99% {np.nanpercentile(d, 99):.1f} mm; inside/outside correct across 1 cm at {ok.mean() * 100:.1f}% of points; "
              f"outside sign {'+' if np.median(sp) > np.median(sm) else '-'}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["encode", "check"])
    ap.add_argument("car_dir")
    ap.add_argument("out_dir")
    ap.add_argument("--frame", default="yup", choices=list(FRAMES))
    ap.add_argument("--ids", default="")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    cmd_encode(args) if args.cmd == "encode" else cmd_check(args)


if __name__ == "__main__":
    main()
