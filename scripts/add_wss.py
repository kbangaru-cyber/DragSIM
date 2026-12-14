"""Add DrivAerNet++ wall shear stress (read straight from the zips) to the per-car .npz files.

Each <car_dir>/<car_id>.npz from convert_pressure.py gains:
  wall_shear_stress  float32 (N, 3)  wall shear stress at each point, same point order as `points`

The wall shear stress files hold the same surface as the pressure files, with the points in a
different order (and the faces listed in a different order). Each point is matched to its twin by
position; a car is accepted only if the match is one to one, every pair is within MATCH_TOL, and
the set of faces is identical after renumbering.
Only the per-point values are kept (the per-face values and patch ids in the source are dropped).

A car is written to a temporary name, read back and compared, then renamed over the old file.
With --delete, a zip is deleted only after every car in it is done and checked.
Cars that already hold wall shear stress are checked and skipped, so the run can be restarted.

Cars named in --skip are left out (their zip is still deleted with --delete).

Usage: python -I add_wss.py <car_dir> <zip> [<zip> ...] [--delete] [--workers N] [--skip id1,id2]
"""
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np
from scipy.spatial import cKDTree

FIELDS = ("points", "pressure", "faces", "face_sizes", "wall_shear_stress")
MATCH_TOL = 1e-5  # metres; the source text keeps about 6 digits, so twins differ by ~1e-7


def section(b, tag, next_tag):
    """Text of the data that follows the line starting with tag, up to the line starting with next_tag."""
    i = b.index(b"\n" + tag) + 1
    s = b.index(b"\n", i) + 1
    e = b.index(b"\n" + next_tag, s) if next_tag else len(b)
    return b[i:s].split(), b[s:e].decode()


def parse_wss(b):
    """VTK 5.1 legacy ASCII with points, polygons and per-point wallShearStress."""
    assert b[:200].split(b"\n")[2].strip() == b"ASCII"
    w, s = section(b, b"POINTS", b"POLYGONS")
    n = int(w[1])
    points = np.fromstring(s, dtype=np.float64, sep=" ").reshape(n, 3)
    _, s = section(b, b"OFFSETS", b"CONNECTIVITY")
    offsets = np.fromstring(s, dtype=np.int64, sep=" ")
    _, s = section(b, b"CONNECTIVITY", b"CELL_DATA")
    conn = np.fromstring(s, dtype=np.int64, sep=" ")
    tail = b[b.index(b"\nPOINT_DATA"):]
    w, s = section(tail, b"wallShearStress", None)
    assert int(w[1]) == 3 and int(w[2]) == n
    wss = np.fromstring(s, dtype=np.float64, sep=" ").reshape(n, 3)
    assert offsets[0] == 0 and offsets[-1] == conn.size
    return points, np.diff(offsets), conn, wss


def face_set(conn, sizes):
    """Faces as rows of sorted corner numbers (padded), rows sorted: equal arrays mean the same faces."""
    sizes = sizes.astype(np.int64)
    m, k = len(sizes), int(sizes.max())
    start = np.concatenate([[0], np.cumsum(sizes)[:-1]])
    col = np.arange(conn.size) - np.repeat(start, sizes)
    t = np.full((m, k), np.iinfo(np.int64).max)
    t[np.repeat(np.arange(m), sizes), col] = conn
    t.sort(axis=1)
    return t[np.lexsort(t.T[::-1])]


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def add_one(task):
    zip_path, member, car_dir = task
    car_id = os.path.splitext(os.path.basename(member))[0]
    path = os.path.join(car_dir, car_id + ".npz")
    d = load(path)
    if "wall_shear_stress" in d:
        assert d["wall_shear_stress"].shape == d["points"].shape
        return car_id, float(np.abs(d["wall_shear_stress"]).max())
    with zipfile.ZipFile(zip_path) as z:
        b = z.read(member)
    points, sizes, conn, wss = parse_wss(b)
    assert len(points) == len(d["points"]), (car_id, len(points), len(d["points"]))
    dist, idx = cKDTree(points).query(d["points"].astype(np.float64))
    assert dist.max() < MATCH_TOL, (car_id, dist.max())
    assert np.unique(idx).size == len(idx), (car_id, "points do not match one to one")
    inv = np.empty(len(idx), np.int64)
    inv[idx] = np.arange(len(idx))
    assert np.array_equal(face_set(inv[conn], sizes), face_set(d["faces"], d["face_sizes"])), (car_id, "faces differ")
    assert np.isfinite(wss).all()
    d["wall_shear_stress"] = wss[idx].astype(np.float32)
    tmp = os.path.join(car_dir, car_id + ".tmp.npz")
    np.savez_compressed(tmp, **{k: d[k] for k in FIELDS})
    back = load(tmp)
    for k in FIELDS:
        assert back[k].dtype == d[k].dtype and np.array_equal(back[k], d[k]), (car_id, k)
    os.replace(tmp, path)
    return car_id, float(np.abs(d["wall_shear_stress"]).max())


def main():
    args = sys.argv[1:]
    delete = "--delete" in args
    workers = 12
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        del args[i:i + 2]
    skip = set()
    if "--skip" in args:
        i = args.index("--skip")
        skip = set(args[i + 1].split(","))
        del args[i:i + 2]
    args = [a for a in args if a != "--delete"]
    car_dir, zips = args[0], sorted(args[1:], key=os.path.basename)

    members = {}
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            members[zp] = sorted(n for n in z.namelist() if n.endswith(".vtk")
                                 and os.path.splitext(os.path.basename(n))[0] not in skip)
        missing = [m for m in members[zp]
                   if not os.path.exists(os.path.join(car_dir, os.path.splitext(os.path.basename(m))[0] + ".npz"))]
        assert not missing, (zp, "cars without a pressure file", missing[:5], len(missing))
    total = sum(len(m) for m in members.values())
    print(f"{len(zips)} zips, {total} cars, delete={delete}, workers={workers}", flush=True)

    done, t0 = 0, time.time()
    with Pool(workers) as pool:
        for zp in zips:
            n = 0
            for _ in pool.imap_unordered(add_one, [(zp, m, car_dir) for m in members[zp]]):
                n += 1
                done += 1
                if done % 100 == 0:
                    print(f"{done}/{total} cars, {time.time() - t0:.0f} s", flush=True)
            assert n == len(members[zp])
            msg = f"done {os.path.basename(zp)}: {n} cars got wall shear stress and were checked"
            if delete:
                os.remove(zp)
                msg += ", zip deleted"
            print(msg, flush=True)
    print(f"finished {done} cars in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
