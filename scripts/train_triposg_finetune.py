"""Train the decoder from scratch while fine-tuning the TripoSG encoder, end to end (a fair comparison with the
frozen-encoder baseline in train_triposg_decoder.py: the only change is that the encoder learns).

Start: the pretrained TripoSG encoder (point embedding, 1 cross-attention + 8 self-attention blocks, quant layer) and
a decoder with random weights, the baseline's architecture. Same recipe as the baseline: 50 epochs, 8 cars per step,
16,384 random vertices per car, AdamW (0.9, 0.95), weight decay 0.05, clip 1.0, decoder lr 3e-4 with 5% warmup and
cosine to 1e-6, bf16, the same 100 validation cars, best.pt on the lowest pressure + WSS validation error. The encoder
gets 10x lower learning rates on the same schedule. Per car and step:
  - 204,800 area-weighted surface points with outward normals, a new random sample every time,
  - 2,048 tokens picked by farthest point sampling from 8,192 random points (random start while training),
  - the encoder's posterior mean as the latent (no sampling), then the decoder at the vertices.
Validation and test use one fixed sample per car (seed crc32(car_id)) and the fixed token choice used to make the
baseline latents (seed 0, start at index 0). Loss, metrics, splits and outputs are those of train_triposg_decoder.py.

Usage (TripoSG conda env):
  python -I train_triposg_finetune.py train <run_dir> [--epochs N] [--smoke N] [--steps N]   (resumes from last.pt)
  python -I train_triposg_finetune.py test  <run_dir>                                        (best.pt on the test split)
"""
import argparse
import csv
import json
import math
import os
import sys
import time
import zlib

import numpy as np
import torch
import torch.nn as nn
import torch_cluster

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script folder off the path
from encode_triposg import NUM_TOKENS, TRIPOSG_CODE, TRIPOSG_WEIGHTS, surface_points
from train_triposg_decoder import CARS, Q, Decoder, load_box, losses, split_ids, summary, target_stats
from train_triposg_decoder import CFG as BASELINE_CFG

DECODER = {k: BASELINE_CFG[k] for k in ("dim", "heads", "token_layers", "query_layers", "freqs")}
CFG = dict(lr_encoder=3e-5, lr_decoder=3e-4, weight_decay=0.05, clip=1.0, warmup=0.05, final_lr_fraction=1e-6 / 3e-4,
           epochs=50, queries_per_car=16384, cars_per_step=8, micro_batch=2, val_cars=100, workers=2, eval_workers=3,
           seed=0)
# micro_batch 2 and 3 workers keep this 16 GB GPU / 31 GB RAM laptop clear of the Windows commit limit (GPU memory is
# backed by system commit there); a larger machine can raise both. eval_workers is used by the test command only.


class Encoder(nn.Module):
    """The TripoSG VAE encoder path: embed points, pick tokens, cross- then self-attention, posterior mean."""

    def __init__(self, vae):
        super().__init__()
        self.embedder, self.encoder, self.quant = vae.embedder, vae.encoder, vae.quant

    def forward(self, x, seed=None):
        """x: (B, N, 6) points + normals in the box. Returns latents (B, 2048, 64) and token positions (B, 2048, 3)."""
        B, n = x.shape[0], NUM_TOKENS * 4
        idx = torch.as_tensor(np.random.default_rng(seed).choice(x.shape[1], n, replace=False), device=x.device)
        sel = x[:, idx].reshape(B * n, -1)
        batch = torch.arange(B, device=x.device).repeat_interleave(n)
        tok = sel[torch_cluster.fps(sel[:, :3], batch, ratio=0.25, random_start=self.training)].view(B, NUM_TOKENS, -1)
        emb = lambda p: torch.cat([self.embedder(p[..., :3]), p[..., 3:]], -1)
        return self.quant(self.encoder(emb(tok), emb(x)))[..., :64], tok[..., :3]


class Surrogate(nn.Module):
    def __init__(self, decoder_cfg):
        super().__init__()
        sys.path.insert(0, TRIPOSG_CODE)
        from triposg.models.autoencoders import TripoSGVAEModel
        self.enc = Encoder(TripoSGVAEModel.from_pretrained(TRIPOSG_WEIGHTS, subfolder="vae"))  # VAE decoder is dropped
        self.dec = Decoder(decoder_cfg)

    def forward(self, pts, x, seed=None):
        lat, txyz = self.enc(pts, seed)
        return self.dec(lat, txyz, x)


def read_car(car_id, rng, box, mean, std):
    """Surface sample (N, 6), vertex positions in the box (V, 3), normalized targets (V, 4)."""
    with np.load(os.path.join(CARS, car_id + ".npz")) as z:
        P, p, W = z["points"].astype(np.float64), z["pressure"], z["wall_shear_stress"]
        f, s = z["faces"].astype(np.int64), z["face_sizes"].astype(np.int64)
    pts = surface_points(P, f, s, rng, box["center"], box["scale"], box["R"])
    x = (((P - box["center"]) * box["scale"]) @ box["R"].T).astype(np.float32)
    y = ((np.concatenate([p[:, None], W], 1) / Q - mean) / std).astype(np.float32)
    return pts, x, y


class CarSet(torch.utils.data.Dataset):
    """train: a fresh surface sample and random vertices every time; eval: fixed sample, all vertices."""

    def __init__(self, ids, n_query=None):
        self.ids, self.n = ids, n_query
        self.mean, self.std = target_stats()
        self.box = load_box()

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        cid = self.ids[i]
        rng = np.random.default_rng() if self.n else np.random.default_rng(zlib.crc32(cid.encode()))
        pts, x, y = read_car(cid, rng, self.box, self.mean, self.std)
        if self.n:
            idx = rng.choice(len(x), self.n, replace=False)
            return pts, x[idx], y[idx]
        return cid, pts, x, y


@torch.no_grad()
def evaluate(model, ids, workers, chunk=65536):
    """Per car relative L2 over all vertices for pressure, wall shear stress and its magnitude."""
    mean, std = target_stats()
    m, s = torch.tensor(mean).cuda(), torch.tensor(std).cuda()
    model.eval()
    dl = torch.utils.data.DataLoader(CarSet(ids), batch_size=None, num_workers=workers, prefetch_factor=2 if workers else None)
    rows = []
    for cid, pts, x, y in dl:
        with torch.autocast("cuda", dtype=torch.bfloat16):
            lat, txyz = model.enc(pts[None].cuda(), seed=0)
            t = model.dec.tokens(lat, txyz)
            xs = x.cuda()
            pred = torch.cat([model.dec.query(t, xs[None, i:i + chunk])[0].float() for i in range(0, len(xs), chunk)])
        pred, true = pred * s + m, y.cuda() * s + m
        rel = lambda a, b: (torch.linalg.norm(a - b) / torch.linalg.norm(b)).item()
        rows.append({"car_id": cid, "rel_l2_pressure": rel(pred[:, 0], true[:, 0]),
                     "rel_l2_wss": rel(pred[:, 1:], true[:, 1:]),
                     "rel_l2_wss_magnitude": rel(pred[:, 1:].norm(dim=1), true[:, 1:].norm(dim=1))})
    model.train()
    return rows


def log_metrics(path, row):
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if new:
            w.writeheader()
        w.writerow(row)


def train(args):
    c = dict(CFG, epochs=args.epochs)
    os.makedirs(args.run_dir, exist_ok=True)
    json.dump(c, open(os.path.join(args.run_dir, "config.json"), "w"), indent=2)
    torch.manual_seed(c["seed"])
    torch.cuda.set_per_process_memory_fraction(0.92)  # fail with out-of-memory instead of spilling into slow shared memory
    ids = split_ids()
    train_ids = ids["train"][:args.smoke] if args.smoke else ids["train"]
    val_ids = sorted(np.random.default_rng(c["seed"]).choice(ids["val"], 10 if args.smoke else c["val_cars"], replace=False))
    dl = torch.utils.data.DataLoader(CarSet(train_ids, c["queries_per_car"]), batch_size=c["cars_per_step"], shuffle=True,
                                     num_workers=c["workers"], drop_last=True, persistent_workers=True, prefetch_factor=2)
    model, dec_cfg = Surrogate(DECODER).cuda(), DECODER
    opt = torch.optim.AdamW([{"params": model.enc.parameters(), "lr": c["lr_encoder"]},
                             {"params": model.dec.parameters(), "lr": c["lr_decoder"]}],
                            weight_decay=c["weight_decay"], betas=(0.9, 0.95))
    total = c["epochs"] * len(dl)
    warm = max(1, int(c["warmup"] * total))
    fl = c["final_lr_fraction"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda k: (k + 1) / warm if k < warm else
                                              fl + (1 - fl) * 0.5 * (1 + math.cos(math.pi * (k - warm) / max(1, total - warm))))
    start, best = 0, float("inf")
    last = os.path.join(args.run_dir, "last.pt")
    metrics_path = os.path.join(args.run_dir, "metrics.csv")
    if os.path.exists(last):
        ck = torch.load(last, map_location="cuda", weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start, best = ck["epoch"] + 1, ck["best"]
        print(f"resumed after epoch {ck['epoch'] + 1}", flush=True)
    n_enc, n_dec = (sum(p.numel() for p in m.parameters()) for m in (model.enc, model.dec))
    print(f"{len(train_ids)} train cars, {len(val_ids)} val cars, {len(dl)} steps per epoch, {c['epochs']} epochs, "
          f"encoder {n_enc / 1e6:.1f}M + decoder {n_dec / 1e6:.1f}M parameters", flush=True)
    mb = c["micro_batch"]
    for epoch in range(start, c["epochs"]):
        t0, sp, sw, n = time.time(), 0.0, 0.0, 0
        t_ready = time.time()
        for step, (pts, x, y) in enumerate(dl, 1):
            t_got = time.time()
            opt.zero_grad(set_to_none=True)
            for i in range(0, len(pts), mb):  # micro-batches add up to one step of cars_per_step cars
                p_, x_, y_ = (a[i:i + mb].cuda(non_blocking=True) for a in (pts, x, y))
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    pred = model(p_, x_)
                lp, lw = losses(pred, y_)
                loss = (lp + lw) * len(p_) / len(pts)
                assert torch.isfinite(loss), "loss is not finite"
                loss.backward()
                sp, sw = sp + lp.item() * len(p_) / len(pts), sw + lw.item() * len(p_) / len(pts)
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["clip"])
            opt.step()
            sched.step()
            n += 1
            if step % 100 == 0:
                print(f"  epoch {epoch + 1} step {step}/{len(dl)}: loss p {sp / n:.4f} wss {sw / n:.4f} | "
                      f"{(time.time() - t0) / step:.2f} s/step | GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
            if args.steps:  # speed check: time waiting for data vs. time on the GPU
                torch.cuda.synchronize()
                print(f"  step {step}: data wait {t_got - t_ready:.2f} s, compute {time.time() - t_got:.2f} s", flush=True)
                t_ready = time.time()
            if args.steps and step >= args.steps:
                print(f"stopped after {step} steps: {(time.time() - t0) / step:.2f} s/step, "
                      f"GPU peak {torch.cuda.max_memory_allocated() / 1e9:.1f} GB", flush=True)
                return
        train_time = time.time() - t0
        val = summary(evaluate(model, val_ids, 0))  # in-process: more workers next to the training ones would exhaust memory
        lrs = sched.get_last_lr()
        row = {"epoch": epoch + 1, "loss_pressure": sp / n, "loss_wss": sw / n, "lr_encoder": lrs[0], "lr_decoder": lrs[1],
               "train_s": round(train_time), "val_s": round(time.time() - t0 - train_time), **val}
        log_metrics(metrics_path, row)
        score = val["rel_l2_pressure"] + val["rel_l2_wss"]
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(), "epoch": epoch,
              "best": min(best, score), "config": c, "decoder_config": dec_cfg}
        torch.save(ck, last + ".tmp"); os.replace(last + ".tmp", last)
        if score < best:
            best = score
            torch.save({"model": model.state_dict(), "epoch": epoch, "config": c, "decoder_config": dec_cfg},
                       os.path.join(args.run_dir, "best.pt"))
        print(f"epoch {epoch + 1}/{c['epochs']}: train loss p {sp / n:.4f} wss {sw / n:.4f} | val rel L2 pressure "
              f"{val['rel_l2_pressure'] * 100:.2f}% wss {val['rel_l2_wss'] * 100:.2f}% | {train_time:.0f}+{row['val_s']} s"
              f"{' | best' if score <= best else ''}", flush=True)
    print("training finished", flush=True)


def test(args):
    ck = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cpu", weights_only=False)
    model = Surrogate(ck["decoder_config"])
    model.load_state_dict(ck["model"])
    model = model.cuda()
    ids = split_ids()["test"]
    t0 = time.time()
    rows = evaluate(model, ids, ck["config"]["eval_workers"])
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
    ap.add_argument("--steps", type=int, default=0, help="stop after N steps of the first epoch (speed and memory check)")
    args = ap.parse_args()
    train(args) if args.cmd == "train" else test(args)


if __name__ == "__main__":
    main()
