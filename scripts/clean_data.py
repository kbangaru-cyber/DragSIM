"""Clean the curated DrivAerNet++ surface data in place and record what was done.

For every car file <car_dir>/<car_id>.npz:
1. Mirrored half-car simulations (mesh and pressure are exact mirror images across y = 0; these are
   the E_S, F_S and N_S sets): the y > 0 half is a copy of the simulated y < 0 half, but its sideways
   wall shear stress was not sign-flipped. Fix: wall_shear_stress[:, 1] *= -1 where y > 0.
   Checked afterwards: the friction field is an exact mirror image (tau_y changes sign across y = 0).
   Which half is the copy was found by comparing with full-car (F_D) simulations, where sideways
   friction at the front corners has the same sign relative to the side on both halves.
2. Faces are rewound so every face normal (right-hand rule over its corner order) points out of the car:
   oppositely wound halves are made consistent, then all faces flip if the enclosed volume is negative.
3. prep_version = 1 is added so a restarted run skips finished cars.
Pressure values are not changed. The original wall shear stress is recovered exactly by flipping
tau_y back where y > 0, for cars with wss_y_flipped = 1 in the manifest.

Also writes <car_dir>/prep_stats.csv (per-car checks and sums), <car_dir>/prep_info.json (conventions,
normalization statistics from the training split, split counts) and adds columns to manifest.csv.

Usage: python -I clean_data.py <car_dir> <splits_dir> [--workers N]
"""
import csv
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

U = 30.0
Q = 0.5 * U**2
FIELDS = ("points", "pressure", "faces", "face_sizes", "wall_shear_stress")
MIRROR_TOL = 1e-5  # metres; mirrored copies are exact in the source


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def face_geometry(points, faces, sizes):
    """Area vector (right-hand rule) and centroid of every face."""
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    nxt = np.arange(faces.size) + 1
    nxt[start + sizes - 1] = start
    a = 0.5 * np.add.reduceat(np.cross(points[faces], points[faces[nxt]]), start)
    c = np.add.reduceat(points[faces], start) / sizes[:, None]
    return a, c, start


def flip_faces(faces, sizes, start, flip):
    """Reverse the corner order of the faces where flip is True."""
    j = np.arange(faces.size) - np.repeat(start, sizes)
    k = np.repeat(sizes, sizes)
    src = np.repeat(start, sizes) + np.where(np.repeat(flip, sizes), k - 1 - j, j)
    return faces[src]


def clean_one(path):
    car_id = os.path.splitext(os.path.basename(path))[0]
    d = load(path)
    done = "prep_version" in d
    P = d["points"].astype(np.float64)
    W = d["wall_shear_stress"].copy()
    faces, sizes = d["faces"], d["face_sizes"].astype(np.int64)

    # 1. mirrored half-car simulations (set by name, geometry must agree)
    mirrored = not car_id.startswith("F_D")
    dist, twin = cKDTree(P).query(P * [1.0, -1.0, 1.0])
    exact_mirror = bool(dist.max() < MIRROR_TOL and np.array_equal(d["pressure"], d["pressure"][twin]))
    assert exact_mirror == mirrored, (car_id, "name and geometry disagree", float(dist.max()))
    on_plane = np.abs(P[:, 1]) < MIRROR_TOL
    if mirrored and not done:
        W[P[:, 1] > MIRROR_TOL, 1] *= -1
    if mirrored:
        off = ~on_plane
        assert np.array_equal(W[off, 0], W[twin[off], 0]) and np.array_equal(W[off, 2], W[twin[off], 2]), car_id
        assert np.array_equal(W[off, 1], -W[twin[off], 1]), (car_id, "friction is not a mirror image")

    # 2. outward face winding
    a, c, start = face_geometry(P, faces, sizes)
    total = np.linalg.norm(a, axis=1).sum()
    if not done:
        if abs(a[:, 1].sum()) > 0.05 * total:  # halves wound oppositely
            faces = flip_faces(faces, sizes, start, c[:, 1] > 0)
            a, c, start = face_geometry(P, faces, sizes)
        if (c * a).sum() < 0:  # enclosed volume negative: normals point in
            faces = flip_faces(faces, sizes, start, np.ones(len(sizes), bool))
            a, c, start = face_geometry(P, faces, sizes)
    volume = float((c * a).sum() / 3.0)
    net = float(np.linalg.norm(a.sum(0)) / total)
    assert volume > 0 and net < 0.01, (car_id, volume, net)

    if not done:
        out = {"points": d["points"], "pressure": d["pressure"], "faces": faces.astype(np.int32),
               "face_sizes": d["face_sizes"], "wall_shear_stress": W, "prep_version": np.int8(1)}
        tmp = os.path.join(os.path.dirname(path), car_id + ".tmp.npz")
        np.savez_compressed(tmp, **out)
        back = load(tmp)
        for k in out:
            assert np.array_equal(back[k], out[k]), (car_id, k)
        os.replace(tmp, path)

    # checks and sums for normalization (coefficients: divide by 0.5 U^2)
    cp = d["pressure"].astype(np.float64) / Q
    cf = W.astype(np.float64) / Q
    area = np.linalg.norm(a, axis=1)
    pf = np.add.reduceat(d["pressure"].astype(np.float64)[faces], start) / sizes
    wf = np.add.reduceat(W.astype(np.float64)[faces], start) / sizes[:, None]
    row = {
        "car_id": car_id, "sim_type": "mirrored_half" if mirrored else "full", "wss_y_flipped": int(mirrored),
        "n_points": len(P), "volume_m3": round(volume, 4), "net_area_ratio": round(net, 6),
        "tau_y_on_plane_max": float(np.abs(W[on_plane, 1]).max()) if mirrored and on_plane.any() else 0.0,
        "drag_area_pressure_m2": float(-(pf * a[:, 0]).sum() / Q),
        "drag_area_friction_m2": float(-(wf[:, 0] * area).sum() / Q),
        "cp_min": float(cp.min()), "cp_max": float(cp.max()),
        "n": len(P), "s_cp": cp.sum(), "ss_cp": (cp**2).sum(),
    }
    for i, ax in enumerate("xyz"):
        row[f"s_cf{ax}"] = cf[:, i].sum()
        row[f"ss_cf{ax}"] = (cf[:, i] ** 2).sum()
    return row


def work(path):
    try:
        return clean_one(path)
    except Exception as e:  # report the car, leave its file as it was
        return {"car_id": os.path.splitext(os.path.basename(path))[0], "error": repr(e)}


def main():
    args = sys.argv[1:]
    workers = 12
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        del args[i:i + 2]
    car_dir, splits_dir = args
    files = sorted(f for f in glob.glob(os.path.join(car_dir, "*.npz")) if not f.endswith(".tmp.npz"))
    split_of = {}
    for s in ("train", "val", "test"):
        for line in open(os.path.join(splits_dir, f"{s}_design_ids.txt")):
            if line.strip():
                split_of[line.strip()] = s
    print(f"{len(files)} cars, workers={workers}", flush=True)

    rows, failed, t0 = [], [], time.time()
    with Pool(workers) as pool:
        for r in pool.imap_unordered(work, files, chunksize=4):
            if "error" in r:
                failed.append(r)
                print(f"FAILED {r['car_id']}: {r['error']}", flush=True)
                continue
            r["split"] = split_of.get(r["car_id"], "unassigned")
            rows.append(r)
            if len(rows) % 500 == 0:
                print(f"{len(rows)}/{len(files)} cars, {time.time() - t0:.0f} s", flush=True)
    rows.sort(key=lambda r: r["car_id"])
    if failed:
        with open(os.path.join(car_dir, "prep_failures.txt"), "w") as f:
            f.writelines(f"{r['car_id']}\t{r['error']}\n" for r in failed)
        print(f"{len(failed)} cars failed (prep_failures.txt); manifest and prep_info not written", flush=True)
        return

    with open(os.path.join(car_dir, "prep_stats.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    by_id = {r["car_id"]: r for r in rows}
    man = os.path.join(car_dir, "manifest.csv")
    old = list(csv.DictReader(open(man, newline="")))
    assert {r["car_id"] for r in old} == set(by_id), "manifest and files differ"
    keep = [k for k in old[0] if k not in ("split", "sim_type", "wss_y_flipped")]
    with open(man + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keep + ["split", "sim_type", "wss_y_flipped"])
        w.writeheader()
        for r in old:
            b = by_id[r["car_id"]]
            w.writerow({**{k: r[k] for k in keep}, "split": b["split"], "sim_type": b["sim_type"],
                        "wss_y_flipped": b["wss_y_flipped"]})
    os.replace(man + ".tmp", man)

    train = [r for r in rows if r["split"] == "train"]
    n = sum(r["n"] for r in train)
    def stat(key):
        m = sum(r["s_" + key] for r in train) / n
        return {"mean": m, "std": (sum(r["ss_" + key] for r in train) / n - m * m) ** 0.5}
    in_splits = set(split_of)
    info = {
        "fields": {"points": "float32 (N,3) metres; x along the car (front at small x), y across, z up, ground at z = 0",
                   "pressure": "float32 (N,) kinematic pressure p/rho in m2/s2, relative to free stream",
                   "wall_shear_stress": "float32 (N,3) kinematic, m2/s2; OpenFOAM sign: stress on the fluid, so the friction force on the car is -sum(tau * face area)",
                   "faces / face_sizes": "int32 flat corner list / uint8 corner counts; corner order gives outward normals (right-hand rule)"},
        "flow": {"speed_m_s": U, "direction": "+x (head-on)", "q_kinematic": Q,
                 "coefficients": "Cp = pressure / q, Cf = wall_shear_stress / q"},
        "cleaning": {"version": 1,
                     "wss_sign_fix": "cars with wss_y_flipped = 1 (mirrored half-car simulations): tau_y was negated where y > 0; negate it again to get the original DrivAerNet++ labels",
                     "faces": "rewound outward for all cars",
                     "pressure": "unchanged (mirror-tip spikes kept)"},
        "normalization_train_split": {"cars": len(train), "points": n, "Cp": stat("cp"),
                                      "Cf_x": stat("cfx"), "Cf_y": stat("cfy"), "Cf_z": stat("cfz")},
        "leaderboard_normalization": {
            "note": "used by DrivAerNet++ / GAOT for MSE and MAE on z-scored raw fields; WSS values were computed on the original (uncorrected) labels",
            "pressure": {"mean": -93.4105, "std": 120.7879},
            "wss": {"mean": [-0.6717, 0.0364, -0.0846], "std": [0.8199, 0.4510, 0.7811]}},
        "splits": {s: sum(1 for r in rows if r["split"] == s) for s in ("train", "val", "test", "unassigned")},
        "official_ids_missing_here": sorted(in_splits - set(by_id)),
        "sim_types": {t: sum(1 for r in rows if r["sim_type"] == t) for t in ("mirrored_half", "full")},
    }
    json.dump(info, open(os.path.join(car_dir, "prep_info.json"), "w"), indent=2)
    print(f"finished {len(rows)} cars in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
