"""Animated GIF of predicted surface pressure, one shape after the other, isometric view.

Each shape starts in plain gray; a front moves from its front to its rear and paints the predicted Cp behind it,
as if the flow were passing over it. Then the full field holds, fades back to gray and the next shape follows.

Two modes:
  cars  the test cars with the median pressure error for each chosen configuration (default: six configurations
        covering the three body types), so the picture shows typical predictions, not the best ones
  mesh  one shape predicted by predict_mesh.py (no ground truth)

Each shape is rasterized once (own z-buffer rasterizer in torch, 2x supersampled) into per-pixel buffers of
streamwise x, predicted Cp and normal; every frame is then only a recoloring of those buffers.

Usage (TripoSG conda env):
  python -I render_prediction_gif.py <run_dir> [--configs E_S_WW_WM,...] [--grid 2x3] [--out <gif>]
  (--grid shows all cars at once in rows x columns, all swept together; without it they come one after the other)
  --turntable SECONDS: after the sweep, turn the painted shapes once around the vertical axis (re-rendered per frame)
  python -I render_prediction_gif.py <run_dir> --mesh-pred <pred.npz> --label "Name" [--out <gif>]
"""
import argparse
import csv
import os
import sys

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # -I leaves the script folder off the path
from train_triposg_decoder import CARS, Q, Decoder, load_box, load_car, target_stats

BODY = {"E": "Estateback", "F": "Fastback", "N": "Notchback"}
CONFIGS = ["E_S_WW_WM", "E_S_WWC_WM", "F_D_WM_WW", "F_S_WWC_WM", "N_S_WW_WM", "N_S_WWC_WM"]
PANEL_W, PANEL_H, SS = 860, 470, 2          # panel size in output pixels, supersampling factor
CELL_W, CELL_H = 540, 320                    # panel size of one grid cell
FPS, SWEEP_S, HOLD_S, FADE_S, START_S = 20, 4.0, 1.5, 0.5, 0.4
CP_LIM = 1.0                                 # color range is [-CP_LIM, CP_LIM]
BG, INK, INK2 = (25, 25, 25), (239, 239, 239), (156, 156, 156)
BASE = np.array([0.36, 0.37, 0.39])         # unpainted color
# diverging map: blue (suction) - light neutral gray - red (overpressure)
STOPS = np.array([[14, 61, 126], [35, 112, 205], [132, 185, 243], [225, 225, 225],
                  [243, 160, 140], [214, 69, 47], [138, 28, 18]]) / 255.0
FONT = "C:/Windows/Fonts/segoeui.ttf"
FONT_B = "C:/Windows/Fonts/segoeuib.ttf"


def pick_cars(run_dir, configs):
    """Median-pressure-error test car of each configuration: (car_id, name, line under the name)."""
    rows = list(csv.DictReader(open(os.path.join(run_dir, "test_per_car.csv"))))
    out = []
    for cfg in configs:
        rr = sorted((r for r in rows if r["car_id"].startswith(cfg + "_")), key=lambda r: float(r["rel_l2_pressure"]))
        m = rr[len(rr) // 2]
        name = BODY[cfg[0]] + (", full-car sim" if cfg.startswith("F_D") else "")
        out.append((m["car_id"], name, f"{m['car_id']}   pressure error {float(m['rel_l2_pressure']) * 100:.1f}%"))
    return out


@torch.no_grad()
def predict_cp(model, car_id, chunk=65536):
    mean, std = target_stats()
    lat, txyz, x, _ = load_car(car_id, mean, std, load_box())
    with torch.autocast("cuda", dtype=torch.bfloat16):
        t = model.tokens(torch.as_tensor(lat)[None].cuda(), torch.as_tensor(txyz)[None].cuda())
        xs = torch.as_tensor(x).cuda()
        pred = torch.cat([model.query(t, xs[None, i:i + chunk])[0].float() for i in range(0, len(xs), chunk)])
    return (pred[:, 0] * std[0] + mean[0]).cpu().numpy()


def triangles(faces, sizes):
    st = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    k = sizes - 2
    fi = np.repeat(np.arange(len(sizes)), k)
    j = np.arange(k.sum()) - np.repeat(np.cumsum(k) - k, k) + 1
    return np.stack([faces[st[fi]], faces[st[fi] + j], faces[st[fi] + j + 1]], 1)


def camera(az=0.0):
    """Isometric view from front-left-above, turned by az degrees about the vertical axis: forward, right, up."""
    a = np.radians(45.0 + az)
    f = np.array([np.sqrt(2 / 3) * np.cos(a), np.sqrt(2 / 3) * np.sin(a), -1 / np.sqrt(3)])
    r = np.cross(f, [0, 0, 1]); r /= np.linalg.norm(r)
    return f, r, np.cross(r, f)


@torch.no_grad()
def rasterize(uv, depth, tri, W, H, chunk=8_000_000):
    """Nearest triangle per pixel (pixel centers). Returns triangle id (-1 = background) and barycentrics."""
    dev = "cuda"
    uv, depth, tri = (torch.as_tensor(a, device=dev) for a in (uv, depth, tri))
    a, b, c = uv[tri[:, 0]], uv[tri[:, 1]], uv[tri[:, 2]]
    area = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (b[:, 1] - a[:, 1]) * (c[:, 0] - a[:, 0])
    lo = torch.floor(torch.minimum(torch.minimum(a, b), c) - 0.5).clamp(min=0).long()
    hi = torch.ceil(torch.maximum(torch.maximum(a, b), c) - 0.5).long()
    hi[:, 0].clamp_(max=W - 1); hi[:, 1].clamp_(max=H - 1)
    nx, ny = (hi[:, 0] - lo[:, 0] + 1).clamp(min=0), (hi[:, 1] - lo[:, 1] + 1).clamp(min=0)
    keep = torch.nonzero((area.abs() > 1e-12) & (nx > 0) & (ny > 0))[:, 0]
    zmin, zmax = depth.min(), depth.max()
    zq = ((depth - zmin) / (zmax - zmin) * (2 ** 30)).long()
    best = torch.full((W * H,), torch.iinfo(torch.int64).max, dtype=torch.int64, device=dev)
    cnt = (nx * ny)[keep]
    cum = torch.cumsum(cnt, 0)
    start = 0
    while start < len(keep):
        end = int(torch.searchsorted(cum, cum[start] - cnt[start] + chunk, right=True).clamp(min=start + 1))
        ids = keep[start:end]
        n = (nx * ny)[ids]
        t = torch.repeat_interleave(ids, n)
        k = torch.arange(len(t), device=dev) - torch.repeat_interleave(torch.cumsum(n, 0) - n, n)
        px = lo[t, 0] + k % nx[t]
        py = lo[t, 1] + k // nx[t]
        p = torch.stack([px + 0.5, py + 0.5], 1).double()
        w = bary(p, a[t], b[t], c[t], area[t])
        inside = (w >= -1e-9).all(1)
        t, px, py, w = t[inside], px[inside], py[inside], w[inside]
        z = (w * zq[tri[t]].double()).sum(1).long()
        best.scatter_reduce_(0, py * W + px, (z << 32) | t, reduce="amin")
        start = end
    hit = best != torch.iinfo(torch.int64).max
    tid = torch.where(hit, best & 0xFFFFFFFF, torch.full_like(best, -1))
    pix = torch.nonzero(hit)[:, 0]
    t = tid[pix]
    p = torch.stack([pix % W + 0.5, pix // W + 0.5], 1).double()
    w = torch.zeros(W * H, 3, dtype=torch.float64, device=dev)
    w[pix] = bary(p, a[t], b[t], c[t], area[t]).clamp(min=0)
    w /= w.sum(1, keepdim=True).clamp(min=1e-12)
    return tid.view(H, W), w.view(H, W, 3)


def bary(p, a, b, c, area):
    w0 = (b[:, 0] - p[:, 0]) * (c[:, 1] - p[:, 1]) - (b[:, 1] - p[:, 1]) * (c[:, 0] - p[:, 0])
    w1 = (c[:, 0] - p[:, 0]) * (a[:, 1] - p[:, 1]) - (c[:, 1] - p[:, 1]) * (a[:, 0] - p[:, 0])
    w2 = (a[:, 0] - p[:, 0]) * (b[:, 1] - p[:, 1]) - (a[:, 1] - p[:, 1]) * (b[:, 0] - p[:, 0])
    return torch.stack([w0, w1, w2], 1) / area[:, None]


def vertex_normals(P, tri):
    n = np.cross(P[tri[:, 1]] - P[tri[:, 0]], P[tri[:, 2]] - P[tri[:, 0]])
    vn = np.zeros_like(P)
    for i in range(3):
        np.add.at(vn, tri[:, i], n)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def cmap(cp):
    s = np.clip((cp + CP_LIM) / (2 * CP_LIM), 0, 1) * (len(STOPS) - 1)
    i = np.minimum(s.astype(int), len(STOPS) - 2)
    f = (s - i)[..., None]
    return STOPS[i] * (1 - f) + STOPS[i + 1] * f


def car_buffers(P, tri, cp, scale, origin_uv, f, r, u, pw, ph, vn=None):
    """Per-pixel streamwise x, Cp, shading and coverage at SS x the panel size (pw x ph). vn: vertex normals."""
    W, H = pw * SS, ph * SS
    uv = np.stack([(P @ r - origin_uv[0]) * scale + W / 2, -(P @ u - origin_uv[1]) * scale + H / 2], 1)
    tid, w = rasterize(uv, P @ f, tri, W, H)
    tid, w = tid.cpu().numpy(), w.cpu().numpy()
    hit = tid >= 0
    tv = tri[np.where(hit, tid, 0)]                       # (H, W, 3) vertex ids
    interp = lambda a: (a[tv] * w[..., :, None]).sum(-2) if a.ndim == 2 else (a[tv] * w).sum(-1)
    x, c, n = interp(P[:, 0]), interp(cp.astype(np.float64)), interp(vertex_normals(P, tri) if vn is None else vn)
    n /= np.maximum(np.linalg.norm(n, axis=-1, keepdims=True), 1e-12)
    n = np.where((n @ -f)[..., None] < 0, -n, n)          # light the side that faces the camera
    light = -f + 0.6 * u - 0.5 * r
    light /= np.linalg.norm(light)
    half = light - f
    half /= np.linalg.norm(half)
    diffuse = 0.38 + 0.62 * np.clip(n @ light, 0, 1)
    spec = 0.22 * np.clip(n @ half, 0, 1) ** 48
    return {"x": x, "color": cmap(c), "diffuse": diffuse, "spec": spec, "hit": hit.astype(np.float64)}


def frame_panel(buf, front, paint, band):
    """front: sweep position in x (m); paint: overall paint amount 0..1 (for the fade back)."""
    a = np.clip((front - buf["x"]) / band, 0, 1)
    a = a * a * (3 - 2 * a) * paint                       # smooth edge behind the front
    col = BASE * (1 - a[..., None]) + buf["color"] * a[..., None]
    glow = np.exp(-((buf["x"] - front) / (0.35 * band)) ** 2) * 0.35 * (paint > 0.999)
    rgb = col * buf["diffuse"][..., None] + (buf["spec"] + glow)[..., None]
    rgb = np.clip(rgb, 0, 1) * buf["hit"][..., None] + np.array(BG) / 255.0 * (1 - buf["hit"][..., None])
    H, W = rgb.shape[:2]
    rgb = rgb.reshape(H // SS, SS, W // SS, SS, 3).mean((1, 3))
    return (rgb * 255 + 0.5).astype(np.uint8)


def layout(panels, items, subtitle, cols, counter=None, header_h=70, label_h=52, bar_h=70):
    """Panels in a grid of `cols` columns, each with its name and one line under it; shared title and color bar."""
    ph, pw = panels[0].shape[:2]
    rows = -(-len(panels) // cols)
    W = max(pw * cols, 860)
    img = Image.new("RGB", (W, header_h + rows * (ph + label_h) + bar_h), BG)
    d = ImageDraw.Draw(img)
    fb, f1, f2 = ImageFont.truetype(FONT_B, 22), ImageFont.truetype(FONT, 15), ImageFont.truetype(FONT, 13)
    x_off = (W - pw * cols) // 2
    for i, (p, it) in enumerate(zip(panels, items)):
        x, y = x_off + (i % cols) * pw, header_h + (i // cols) * (ph + label_h)
        img.paste(Image.fromarray(p), (x, y))
        d.text((x + pw // 2, y + ph + 4), it["name"], font=f1, fill=INK, anchor="mt")
        d.text((x + pw // 2, y + ph + 26), it["line2"], font=f2, fill=INK2, anchor="mt")
    d.text((24, 14), "Predicted surface pressure coefficient, Cp", font=fb, fill=INK)
    d.text((24, 44), subtitle, font=f2, fill=INK2)
    if counter:
        d.text((W - 24, 20), f"{counter[0] + 1} / {counter[1]}", font=f1, fill=INK2, anchor="rt")
    bw, bx, by = 420, (W - 420) // 2, header_h + rows * (ph + label_h) + 10
    ramp = (cmap(np.linspace(-CP_LIM, CP_LIM, bw))[None].repeat(12, 0) * 255).astype(np.uint8)
    img.paste(Image.fromarray(ramp), (bx, by))
    for v in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tx = bx + (v + CP_LIM) / (2 * CP_LIM) * (bw - 1)
        d.line([(tx, by + 12), (tx, by + 16)], fill=INK2)
        d.text((tx, by + 18), f"{v:g}" if v not in (-1.0, 1.0) else ("≤ -1" if v < 0 else "≥ 1"),
               font=f2, fill=INK2, anchor="mt")
    d.text((bx - 12, by + 6), "suction", font=f2, fill=INK2, anchor="rm")
    d.text((bx + bw + 12, by + 6), "stagnation", font=f2, fill=INK2, anchor="lm")
    return img


def sweep(k, x0, x1, n_start, n_sweep, n_hold, n_fade):
    """Sweep front (m), paint amount and blend band for frame k of one shape's cycle."""
    band = 0.08 * (x1 - x0)
    if k < n_start:
        return x0 - band, 1.0, band
    if k < n_start + n_sweep:
        return x0 - band + (x1 - x0 + 2 * band) * (k - n_start + 1) / n_sweep, 1.0, band
    if k < n_start + n_sweep + n_hold:
        return x1 + 2 * band, 1.0, band
    return x1 + 2 * band, 1.0 - (k - n_start - n_sweep - n_hold + 1) / n_fade, band


def load_cars(run_dir, configs):
    cars = pick_cars(run_dir, configs)
    ck = torch.load(os.path.join(run_dir, "best.pt"), map_location="cuda", weights_only=False)
    model = Decoder(ck["config"]).cuda().eval()
    model.load_state_dict(ck["model"])
    items = []
    for cid, name, line2 in cars:
        with np.load(os.path.join(CARS, cid + ".npz")) as z:
            P, faces, sizes = z["points"].astype(np.float64), z["faces"].astype(np.int64), z["face_sizes"].astype(np.int64)
        items.append({"id": cid, "P": P, "tri": triangles(faces, sizes), "cp": predict_cp(model, cid), "name": name, "line2": line2})
        print("predicted", cid, flush=True)
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--configs", default=",".join(CONFIGS))
    ap.add_argument("--mesh-pred", default=None, help="npz from predict_mesh.py")
    ap.add_argument("--label", default="Mesh")
    ap.add_argument("--grid", default=None, help="rows x columns, e.g. 2x3: all shapes at once")
    ap.add_argument("--turntable", type=float, default=0.0, help="seconds of one full turn after the sweep (0 = none)")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.mesh_pred:
        z = np.load(args.mesh_pred)
        P = z["points"].astype(np.float64)
        items = [{"id": args.label, "P": P, "tri": z["tri"].astype(np.int64), "cp": z["cp"], "name": args.label,
                  "line2": f"placed like a car: {np.ptp(P[:, 0]):.2f} m long, {np.ptp(P[:, 2]):.2f} m tall, no CFD ground truth"}]
        subtitle = "Car-trained model on a shape it has never seen (not a car). Flow runs front to back."
        default_out = os.path.join(os.path.dirname(args.mesh_pred), os.path.splitext(os.path.basename(args.mesh_pred))[0] + "_sweep.gif")
    else:
        configs = args.configs.split(",")
        items = load_cars(args.run_dir, configs)
        np.savez_compressed(os.path.join(args.run_dir, "renders", "predicted_cp.npz"), **{it["id"]: it["cp"] for it in items})
        subtitle = "TripoSG latents + trained decoder, unseen test cars (median error per configuration). Flow runs front to back."
        default_out = os.path.join(args.run_dir, "renders", f"pressure_sweep_{len(items)}cars{'_grid' if args.grid else ''}.gif")
    out = args.out or default_out
    os.makedirs(os.path.dirname(out), exist_ok=True)

    # one common scale so all shapes are drawn at the same size (at every angle when they turn);
    # each shape is drawn centred on its bounding-box centre, which is also the axis it turns about
    pw, ph = (CELL_W, CELL_H) if args.grid else (PANEL_W, PANEL_H)
    cols = int(args.grid.split("x")[1]) if args.grid else 1
    angles = np.arange(0, 360, 15) if args.turntable else [0.0]
    half_r = half_u = 0.0
    for it in items:
        it["c"] = (it["P"].min(0) + it["P"].max(0)) / 2
        it["vn"] = vertex_normals(it["P"], it["tri"])
        for az in angles:
            _, r, u = camera(az)
            half_r = max(half_r, np.abs((it["P"] - it["c"]) @ r).max())
            half_u = max(half_u, np.abs((it["P"] - it["c"]) @ u).max())
    scale = SS * min(0.9 * pw / (2 * half_r), 0.9 * ph / (2 * half_u))

    def render_all(az):
        f, r, u = camera(az)
        return [car_buffers(it["P"], it["tri"], it["cp"], scale, (it["c"] @ r, it["c"] @ u), f, r, u, pw, ph, it["vn"])
                for it in items]

    bufs = render_all(0.0)
    print("rasterized", len(items), "shapes", flush=True)

    steps = [int(round(t * FPS)) for t in (START_S, SWEEP_S, HOLD_S, FADE_S)]
    n_turn = int(round(args.turntable * FPS))
    painted = steps[0] + steps[1] + 1  # a frame index where the shape is fully painted
    xr = [(it["P"][:, 0].min(), it["P"][:, 0].max()) for it in items]
    groups = [list(range(len(items)))] if args.grid else [[i] for i in range(len(items))]
    frames, probe_frames = [], []
    for g in groups:  # a group is shown together: all shapes in grid mode, one shape otherwise
        def show(panels):
            frames.append(layout(panels, [items[i] for i in g], subtitle, cols,
                                 counter=None if args.grid or len(items) == 1 else (g[0], len(items))))
        for k in range(sum(steps)):
            if k == steps[0] + steps[1] + steps[2] and n_turn:  # after the hold: one full turn, fully painted
                for j in range(1, n_turn):
                    tb = render_all(360.0 * j / n_turn)
                    show([frame_panel(tb[i], *sweep(painted, *xr[i], *steps)) for i in g])
                    if j == n_turn // 2:
                        probe_frames.append(frames[-1])
                    if j % 20 == 0:
                        print(f"turntable frame {j}/{n_turn}", flush=True)
            show([frame_panel(bufs[i], *sweep(k, *xr[i], *steps)) for i in g])
            if k in (0, steps[0] + steps[1] // 2, painted):
                probe_frames.append(frames[-1])
    # one shared palette for all frames, built from gray, midway, painted and turned frames
    probe = Image.new("RGB", (frames[0].width, frames[0].height * len(probe_frames)))
    for i, fr in enumerate(probe_frames):
        probe.paste(fr, (0, frames[0].height * i))
    pal = probe.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
    q = [fr.quantize(palette=pal, dither=Image.Dither.NONE) for fr in frames]
    q[0].save(out, save_all=True, append_images=q[1:], duration=int(1000 / FPS), loop=0, optimize=False)
    print(f"wrote {out}: {len(q)} frames, {os.path.getsize(out) / 1e6:.1f} MB", flush=True)


if __name__ == "__main__":
    main()
