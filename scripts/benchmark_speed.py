"""Time the full prediction for one car at batch size 1: surface sampling, TripoSG encoder, decoder.

Stages per car (GPU stages are synchronized):
  sample   area-weighted 204,800 points + normals from the mesh (CPU, numpy)
  encode   frozen TripoSG encoder, including farthest point sampling of the 2,048 tokens (fp16);
           the token selection (torch_cluster farthest point sampling) is also timed alone
  tokens   decoder self-attention over the tokens (bf16)
  query    decoder on 10,000 random vertices (as in CarBench) and on all vertices (chunks of 65,536)
File loading is not timed. Medians over the timed cars are written to <run_dir>/speed.json.

Usage (TripoSG conda env):
  python -I benchmark_speed.py <run_dir> [--cars 20] [--warmup 3]
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script folder off the path
from encode_triposg import NUM_TOKENS, encode_one, load_vae, surface_sample
from train_triposg_decoder import CARS, Decoder, load_box, split_ids


def timed(fn):
    torch.cuda.synchronize()
    t = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - t


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--cars", type=int, default=20)
    ap.add_argument("--warmup", type=int, default=3)
    args = ap.parse_args()
    box = load_box()
    ids = sorted(np.random.default_rng(0).choice(split_ids()["test"], args.cars + args.warmup, replace=False))
    vae = load_vae("cuda")
    ck = torch.load(os.path.join(args.run_dir, "best.pt"), map_location="cuda", weights_only=False)
    model = Decoder(ck["config"]).cuda().eval()
    model.load_state_dict(ck["model"])
    rows = []
    for n, cid in enumerate(ids):
        path = os.path.join(CARS, cid + ".npz")
        with np.load(path) as z:
            P = z["points"].astype(np.float64)
        x = torch.as_tensor((((P - box["center"]) * box["scale"]) @ box["R"].T).astype(np.float32)).cuda()
        x10k = x[torch.randperm(len(x), device="cuda")[:10000]]
        t = time.perf_counter()
        _, pts = surface_sample(path, box["center"], box["scale"], box["R"])  # includes reading faces from disk
        t_sample = time.perf_counter() - t
        pts = torch.as_tensor(pts)[None].to("cuda", dtype=torch.float16)
        (lat, _, txyz), t_enc = timed(lambda: encode_one(vae, pts))
        _, t_fps = timed(lambda: vae._sample_features(pts, NUM_TOKENS, 0))  # token selection alone (part of encode)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            tok, t_tok = timed(lambda: model.tokens(lat[None], txyz[None]))
            _, t_q10k = timed(lambda: model.query(tok, x10k[None]))
            _, t_qall = timed(lambda: [model.query(tok, x[None, i:i + 65536]) for i in range(0, len(x), 65536)])
        if n >= args.warmup:
            rows.append({"car_id": cid, "vertices": len(P), "sample_s": t_sample, "encode_s": t_enc, "encode_token_selection_s": t_fps, "tokens_s": t_tok,
                         "query_10k_s": t_q10k, "query_all_s": t_qall})
    med = {k: float(np.median([r[k] for r in rows])) for k in rows[0] if k != "car_id"}
    med["model_10k_points_s"] = med["encode_s"] + med["tokens_s"] + med["query_10k_s"]
    med["model_all_vertices_s"] = med["encode_s"] + med["tokens_s"] + med["query_all_s"]
    med["with_sampling_all_vertices_s"] = med["sample_s"] + med["model_all_vertices_s"]
    res = {"gpu": torch.cuda.get_device_name(), "cars_timed": len(rows), "batch_size": 1, "median": med, "per_car": rows}
    json.dump(res, open(os.path.join(args.run_dir, "speed.json"), "w"), indent=2)
    print(json.dumps({k: res[k] for k in ("gpu", "cars_timed")} | {k: round(v * 1000, 1) if k.endswith("_s") else v
                                                                  for k, v in med.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
