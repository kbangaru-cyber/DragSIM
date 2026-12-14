"""Convert DrivAerNet++ pressure VTK files (read straight from the zips) into compact .npz files.

Each car becomes <out_dir>/<car_id>.npz holding:
  points      float32 (N, 3)  surface points
  pressure    float32 (N,)    pressure p at each point, as in the source (kinematic, p/rho)
  faces       int32   (K,)    corner point numbers of all faces, one face after another
  face_sizes  uint8   (M,)    number of corners of each face (3 to 8)
The faces are kept exactly as in the source; they have 3 to 8 corners, so they are stored
as one list plus the corner count of each face.

A car is written to a temporary name, read back and compared, then renamed.
With --delete, a zip is deleted only after every car in it is converted and checked.
Cars already converted are checked and skipped, so the run can be restarted.

Usage: python -I convert_pressure.py <out_dir> <zip> [<zip> ...] [--delete] [--workers N]
"""
import csv
import os
import sys
import time
import zipfile
from multiprocessing import Pool

import numpy as np

FIELDS = ("points", "pressure", "faces", "face_sizes")


def line_end(b, i):
    """Index just past the newline that ends the line starting at i."""
    return b.index(b"\n", i) + 1


def header(b, tag):
    """Find the line that starts with tag; return (its words, index where its data starts)."""
    i = 0 if b.startswith(tag) else b.index(b"\n" + tag) + 1
    j = line_end(b, i)
    return b[i:j].split(), j


def parse_binary(b):
    """VTK 5.1 legacy binary (big-endian)."""
    w, s = header(b, b"POINTS")
    n = int(w[1])
    assert w[2] == b"float"
    points = np.frombuffer(b, ">f4", n * 3, s).reshape(n, 3)
    w, _ = header(b, b"POLYGONS")
    n_off, n_conn = int(w[1]), int(w[2])
    w, s = header(b, b"OFFSETS")
    assert w[1] == b"vtktypeint64"
    offsets = np.frombuffer(b, ">i8", n_off, s)
    w, s = header(b, b"CONNECTIVITY")
    assert w[1] == b"vtktypeint64"
    conn = np.frombuffer(b, ">i8", n_conn, s)
    assert offsets[0] == 0 and offsets[-1] == n_conn
    sizes = np.diff(offsets)
    w, s = header(b, b"p 1 ")
    assert int(w[2]) == n and w[3] == b"float"
    p = np.frombuffer(b, ">f4", n, s)
    return points, p, conn, sizes


def parse_ascii(b):
    """VTK 2.0 legacy ASCII."""
    w, s = header(b, b"POINTS")
    n = int(w[1])
    w2, s2 = header(b, b"POLYGONS")
    points = np.fromstring(b[s:s2].split(b"POLYGONS")[0].decode(), dtype=np.float64, sep=" ")
    assert points.size == n * 3, (points.size, n)
    points = points.reshape(n, 3)
    n_faces, n_vals = int(w2[1]), int(w2[2])
    w3, s3 = header(b, b"POINT_DATA")
    vals = np.fromstring(b[s2:s3].split(b"POINT_DATA")[0].decode(), dtype=np.int64, sep=" ")
    assert vals.size == n_vals, (vals.size, n_vals)
    v = vals.tolist()
    starts = []
    k = 0
    while k < len(v):
        starts.append(k)
        k += v[k] + 1
    starts = np.array(starts)
    assert starts.size == n_faces
    sizes = vals[starts]
    keep = np.ones(vals.size, bool)
    keep[starts] = False
    conn = vals[keep]
    assert int(w3[1]) == n
    w, s = header(b, b"p 1 ")
    assert int(w[2]) == n and w[3] == b"float"
    p = np.fromstring(b[s:].decode(), dtype=np.float64, sep=" ")
    assert p.size == n, (p.size, n)
    return points, p, conn, sizes


def parse(b):
    kind = b[:200].split(b"\n")[2].strip()
    if kind == b"BINARY":
        points, p, conn, sizes = parse_binary(b)
    elif kind == b"ASCII":
        points, p, conn, sizes = parse_ascii(b)
    else:
        raise ValueError(f"unknown VTK kind {kind!r}")
    n = len(points)
    assert sizes.min() >= 3 and sizes.max() <= 255 and sizes.sum() == conn.size
    assert conn.min() >= 0 and conn.max() < n
    assert np.isfinite(points).all() and np.isfinite(p).all()
    return {
        "points": points.astype(np.float32),
        "pressure": p.astype(np.float32),
        "faces": conn.astype(np.int32),
        "face_sizes": sizes.astype(np.uint8),
    }


def stats(car_id, zip_name, d):
    return {
        "car_id": car_id,
        "source_zip": zip_name,
        "n_points": len(d["points"]),
        "n_faces": len(d["face_sizes"]),
        "p_min": float(d["pressure"].min()),
        "p_max": float(d["pressure"].max()),
    }


def load(path):
    with np.load(path) as z:
        return {k: z[k] for k in FIELDS}


def convert_one(task):
    zip_path, member, out_dir = task
    car_id = os.path.splitext(os.path.basename(member))[0]
    out = os.path.join(out_dir, car_id + ".npz")
    zip_name = os.path.basename(zip_path)
    if os.path.exists(out):
        return stats(car_id, zip_name, load(out))
    with zipfile.ZipFile(zip_path) as z:
        b = z.read(member)
    d = parse(b)
    tmp = os.path.join(out_dir, car_id + ".tmp.npz")
    np.savez_compressed(tmp, **d)
    back = load(tmp)
    for k in FIELDS:
        assert back[k].dtype == d[k].dtype and np.array_equal(back[k], d[k]), (car_id, k)
    os.replace(tmp, out)
    return stats(car_id, zip_name, d)


def write_manifest(out_dir, zip_name, rows):
    """Replace this zip's rows in manifest.csv."""
    path = os.path.join(out_dir, "manifest.csv")
    keep = []
    if os.path.exists(path):
        with open(path, newline="") as f:
            keep = [r for r in csv.DictReader(f) if r["source_zip"] != zip_name]
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(sorted(keep + rows, key=lambda r: r["car_id"]))
    os.replace(tmp, path)


def main():
    args = sys.argv[1:]
    delete = "--delete" in args
    workers = 12
    if "--workers" in args:
        i = args.index("--workers")
        workers = int(args[i + 1])
        del args[i:i + 2]
    args = [a for a in args if a != "--delete"]
    out_dir, zips = args[0], sorted(args[1:])
    os.makedirs(out_dir, exist_ok=True)

    members = {}
    for zp in zips:
        with zipfile.ZipFile(zp) as z:
            members[zp] = sorted(n for n in z.namelist() if n.endswith(".vtk"))
    ids = [os.path.basename(m) for ms in members.values() for m in ms]
    assert len(ids) == len(set(ids)), "duplicate car names across zips"
    total = len(ids)
    print(f"{len(zips)} zips, {total} cars, delete={delete}, workers={workers}", flush=True)

    done, t0 = 0, time.time()
    with Pool(workers) as pool:
        for zp in zips:
            rows = []
            for r in pool.imap_unordered(convert_one, [(zp, m, out_dir) for m in members[zp]]):
                rows.append(r)
                done += 1
                if done % 100 == 0:
                    print(f"{done}/{total} cars, {time.time() - t0:.0f} s", flush=True)
            assert len(rows) == len(members[zp])
            write_manifest(out_dir, os.path.basename(zp), rows)
            msg = f"done {os.path.basename(zp)}: {len(rows)} cars converted and checked"
            if delete:
                os.remove(zp)
                msg += ", zip deleted"
            print(msg, flush=True)
    print(f"finished {done} cars in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
