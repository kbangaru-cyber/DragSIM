"""Train a decoder that predicts surface pressure and wall shear stress from frozen TripoSG latents.

Per car the decoder gets the 2,048 TripoSG tokens (64 numbers each) and their positions. The tokens go
through self-attention layers; every vertex then reads from the tokens with cross-attention (vertices never
see each other) and a linear head gives Cp, Cf_x, Cf_y, Cf_z. Vertex positions use the encoder's transform
into the TripoSG box (encode_info.json). Targets are the cleaned coefficients (pressure / 450, wall shear
stress / 450), normalized with the training-split statistics in prep_info.json.

Loss as in AB-UPT: MSE(pressure) + MSE(wall shear stress, 3 components), in normalized units.
Score as in AB-UPT: per car, over all vertices, ||pred - true|| / ||true||, averaged over cars. The score is
the same against the original DrivAerNet++ labels, because the tau_y flip on mirrored cars changes the
sign of prediction and target alike.

Usage (TripoSG conda env, it has CUDA torch):
  python -I train_triposg_decoder.py train <run_dir> [--epochs 50] [--smoke N]   (resumes from last.pt)
  python -I train_triposg_decoder.py test  <run_dir>                              (best.pt on the test split)
"""
import argparse
import csv
import json
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

CARS = "F:/STUDIO.COMPUTE/Physics_informed_GD/DriverNet/data/surface_fields"
LATENTS = "F:/STUDIO.COMPUTE/Physics_informed_GD/DriverNet/data/triposg_latents"  # deleted 2026-12-07 (re-create with encode_triposg.py to rerun this baseline)
BOX = "F:/STUDIO.COMPUTE/Physics_informed_GD/DriverNet/data/triposg_box.json"     # the shared transform into the TripoSG box (copy of encode_info.json)
Q = 450.0  # 0.5 * 30^2, kinematic dynamic pressure
CFG = dict(dim=512, heads=8, token_layers=8, query_layers=2, freqs=10, queries_per_car=16384, cars_per_step=8,
           lr=3e-4, weight_decay=0.05, clip=1.0, warmup=0.05, epochs=50, val_cars=100, workers=8, seed=0)


def split_ids():
    out = {}
    for r in csv.DictReader(open(os.path.join(CARS, "manifest.csv"))):
        out.setdefault(r["split"], []).append(r["car_id"])
    return out


def target_stats():
    s = json.load(open(os.path.join(CARS, "prep_info.json")))["normalization_train_split"]
    keys = ("Cp", "Cf_x", "Cf_y", "Cf_z")
    return (np.array([s[k]["mean"] for k in keys], np.float32), np.array([s[k]["std"] for k in keys], np.float32))


def load_car(car_id, mean, std, box):
    """Latent, token positions, vertex positions in the box, normalized targets (N, 4)."""
    with np.load(os.path.join(LATENTS, car_id + ".npz")) as z:
        lat, txyz = z["mean"].astype(np.float32), z["token_xyz"]
    with np.load(os.path.join(CARS, car_id + ".npz")) as z:
        P, p, W = z["points"].astype(np.float64), z["pressure"], z["wall_shear_stress"]
    x = (((P - box["center"]) * box["scale"]) @ box["R"].T).astype(np.float32)
    y = ((np.concatenate([p[:, None], W], 1) / Q - mean) / std).astype(np.float32)
    return lat, txyz, x, y


def load_box():
    e = json.load(open(BOX))
    return {"center": np.array(e["center"]), "scale": e["scale"], "R": np.array(e["frame_matrix"])}


class TrainSet(torch.utils.data.Dataset):
    def __init__(self, ids, n):
        self.ids, self.n = ids, n
        self.mean, self.std = target_stats()
        self.box = load_box()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        lat, txyz, x, y = load_car(self.ids[i], self.mean, self.std, self.box)
        idx = np.random.default_rng().choice(len(x), self.n, replace=False)
        return lat, txyz, x[idx], y[idx]


class Fourier(nn.Module):
    def __init__(self, freqs):
        super().__init__()
        self.register_buffer("f", (2.0 ** torch.arange(freqs)) * math.pi)
        self.dim = 3 + 6 * freqs

    def forward(self, x):
        a = x[..., None] * self.f
        return torch.cat([x, a.sin().flatten(-2), a.cos().flatten(-2)], -1)


class Attention(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.h, self.q, self.kv, self.o = h, nn.Linear(d, d), nn.Linear(d, 2 * d), nn.Linear(d, d)

    def forward(self, x, ctx):
        B, N, D = x.shape
        q = self.q(x).view(B, N, self.h, -1).transpose(1, 2)
        k, v = self.kv(ctx).view(B, ctx.shape[1], 2, self.h, -1).permute(2, 0, 3, 1, 4)
        return self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(B, N, D))


class Block(nn.Module):
    """Pre-norm block: self-attention (ctx None) or cross-attention to ctx, then an MLP."""
    def __init__(self, d, h):
        super().__init__()
        self.n1, self.nc, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.attn = Attention(d, h)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x, ctx=None):
        h = self.n1(x)
        x = x + self.attn(h, h if ctx is None else self.nc(ctx))
        return x + self.mlp(self.n2(x))


class Decoder(nn.Module):
    def __init__(self, c):
        super().__init__()
        d = c["dim"]
        self.pe = Fourier(c["freqs"])
        self.tok_in, self.tok_pos = nn.Linear(64, d), nn.Linear(self.pe.dim, d)
        self.tok = nn.ModuleList(Block(d, c["heads"]) for _ in range(c["token_layers"]))
        self.q_in = nn.Sequential(nn.Linear(self.pe.dim, d), nn.GELU(), nn.Linear(d, d))
        self.qry = nn.ModuleList(Block(d, c["heads"]) for _ in range(c["query_layers"]))
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4))

    def tokens(self, lat, txyz):
        t = self.tok_in(lat) + self.tok_pos(self.pe(txyz))
        for b in self.tok:
            t = b(t)
        return t

    def query(self, t, x):
        q = self.q_in(self.pe(x))
        for b in self.qry:
            q = b(q, t)
        return self.out(q)

    def forward(self, lat, txyz, x):
        return self.query(self.tokens(lat, txyz), x)


def losses(pred, y):
    pred = pred.float()
    return F.mse_loss(pred[..., 0], y[..., 0]), F.mse_loss(pred[..., 1:], y[..., 1:])


@torch.no_grad()
def evaluate(model, ids, chunk=65536):
    """Per car relative L2 over all vertices for pressure, wall shear stress and its magnitude."""
    mean, std, box = *target_stats(), load_box()
    m, s = torch.tensor(mean).cuda(), torch.tensor(std).cuda()
    model.eval()
    rows = []
    for cid in ids:
        lat, txyz, x, y = load_car(cid, mean, std, box)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            t = model.tokens(torch.as_tensor(lat)[None].cuda(), torch.as_tensor(txyz)[None].cuda())
            xs = torch.as_tensor(x).cuda()
            pred = torch.cat([model.query(t, xs[None, i:i + chunk])[0].float() for i in range(0, len(xs), chunk)])
        pred, true = pred * s + m, torch.as_tensor(y).cuda() * s + m
        rel = lambda a, b: (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()
        rows.append({"car_id": cid, "rel_l2_pressure": rel(pred[:, 0], true[:, 0]),
                     "rel_l2_wss": rel(pred[:, 1:], true[:, 1:]),
                     "rel_l2_wss_magnitude": rel(pred[:, 1:].norm(dim=1), true[:, 1:].norm(dim=1))})
    model.train()
    return rows


def summary(rows):
    return {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "car_id"}


def train(args):
    c = dict(CFG, epochs=args.epochs)
    os.makedirs(args.run_dir, exist_ok=True)
    json.dump(c, open(os.path.join(args.run_dir, "config.json"), "w"), indent=2)
    torch.manual_seed(c["seed"])
    ids = split_ids()
    train_ids = ids["train"][:args.smoke] if args.smoke else ids["train"]
    val_ids = sorted(np.random.default_rng(c["seed"]).choice(ids["val"], 10 if args.smoke else c["val_cars"], replace=False))
    dl = torch.utils.data.DataLoader(TrainSet(train_ids, c["queries_per_car"]), batch_size=c["cars_per_step"], shuffle=True,
                                     num_workers=c["workers"], drop_last=True, persistent_workers=True, prefetch_factor=4)
    model = Decoder(c).cuda()
    opt = torch.optim.AdamW(model.parameters(), lr=c["lr"], weight_decay=c["weight_decay"], betas=(0.9, 0.95))
    total = c["epochs"] * len(dl)
    warm = max(1, int(c["warmup"] * total))
    floor = 1e-6 / c["lr"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else
                                              floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm))))
    start, best = 0, float("inf")
    last = os.path.join(args.run_dir, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed after epoch {ck['epoch'] + 1}", flush=True)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"{len(train_ids)} train cars, {len(val_ids)} val cars, {len(dl)} steps per epoch, {c['epochs']} epochs, "
          f"{n_par / 1e6:.1f}M parameters", flush=True)
    metrics_path = os.path.join(args.run_dir, "metrics.csv")
    for epoch in range(start, c["epochs"]):
        t0, sp, sw, n = time.time(), 0.0, 0.0, 0
        for lat, txyz, x, y in dl:
            lat, txyz, x, y = (a.cuda(non_blocking=True) for a in (lat, txyz, x, y))
            with torch.autocast("cuda", dtype=torch.bfloat16):
                pred = model(lat, txyz, x)
            lp, lw = losses(pred, y)
            loss = lp + lw
            assert torch.isfinite(loss), "loss is not finite"
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            opt.step()
            sched.step()
            sp, sw, n = sp + lp.item(), sw + lw.item(), n + 1
        train_time = time.time() - t0
        val = summary(evaluate(model, val_ids))
        row = {"epoch": epoch + 1, "loss_pressure": sp / n, "loss_wss": sw / n, "lr": sched.get_last_lr()[0],
               "train_s": round(train_time), "val_s": round(time.time() - t0 - train_time), **val}
        new = not os.path.exists(metrics_path)
        with open(metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if new:
                w.writeheader()
            w.writerow(row)
        score = val["rel_l2_pressure"] + val["rel_l2_wss"]
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
              "best": min(best, score), "config": c}
        torch.save(ck, last + ".tmp"); os.replace(last + ".tmp", last)
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": c}, os.path.join(args.run_dir, "best.pt"))
        print(f"epoch {epoch + 1}/{c['epochs']}: train loss p {sp / n:.4f} wss {sw / n:.4f} | val rel L2 pressure "
              f"{val['rel_l2_pressure'] * 100:.2f}% wss {val['rel_l2_wss'] * 100:.2f}% | {train_time:.0f}+{row['val_s']} s"
              f"{' | best' if score <= best else ''}", flush=True)
    print("training finished", flush=True)


def test(args):
    ck = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cuda", weights_only=False)
    model = Decoder(ck["config"]).cuda()
    model.load_state_dict(ck["model"])
    ids = split_ids()["test"]
    t0 = time.time()
    rows = evaluate(model, ids)
    with open(os.path.join(args.run_dir, "test_per_car.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    full = [r for r in rows if r["car_id"].startswith("F_D")]
    res = {"best_epoch": ck["epoch"] + 1, "test_cars": len(rows), "all": summary(rows), "full_car_sims": summary(full),
           "mirrored_half_sims": summary([r for r in rows if not r["car_id"].startswith("F_D")]), "seconds": round(time.time() - t0)}
    json.dump(res, open(os.path.join(args.run_dir, "test_results.json"), "w"), indent=2)
    print(json.dumps(res, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "test"])
    ap.add_argument("run_dir")
    ap.add_argument("--epochs", type=int, default=CFG["epochs"])
    ap.add_argument("--smoke", type=int, default=0, help="train on only the first N training cars (quick check)")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else test(args)


if __name__ == "__main__":
    main()
