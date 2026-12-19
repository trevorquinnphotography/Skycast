#!/usr/bin/env python3
"""Turn Met Éireann's open radar scans into map images for Skycast.

Every run:
  1. lists https://opendata2.met.ie/radar/latest/ for the Shannon (PAGZ40) and
     Dublin (PAGZ41) polar volume files (ODIM HDF5, one every 5 minutes);
  2. for each 5-minute slot in the last 2 hours that has no image yet, reads the
     lowest elevation scan of each radar, maps it onto a Web Mercator grid over
     Ireland, keeps the stronger echo where the radars overlap, colours it and
     saves frames/YYYYMMDDHHMM.png;
  3. deletes frames older than 2 hours and writes index.json for the app.

Data: Met Éireann, CC BY 4.0. Copyright Met Éireann. Source www.met.ie.
This is a derived product: lowest-elevation reflectivity, merged and recoloured.
"""
import io, json, math, os, re, sys, time
from datetime import datetime, timezone

import h5py
import numpy as np
import requests
from PIL import Image

BASE = "https://opendata2.met.ie/radar/latest/"
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
KEEP_SECONDS = 2 * 3600 + 600
VERSION = 2  # bump to rebuild existing frames after a processing change
NEAR_MASK_M = 12000  # ignore the first 12 km around each radar (ground clutter)
# Area covered by the image (degrees) and its size in pixels (~1 km per pixel).
SOUTH, NORTH, WEST, EAST = 50.9, 55.9, -11.3, -4.7
WIDTH = 460
# Colours (match the app's legend): dBZ thresholds -> RGBA
SCALE = [  # (min dBZ, (r, g, b, a))
    (12, (158, 202, 225, 150)),   # light (drizzle / light rain)
    (22, (66, 146, 198, 190)),    # moderate
    (32, (8, 81, 156, 215)),      # heavy
    (42, (84, 39, 143, 230)),     # very heavy
    (52, (200, 30, 120, 240)),    # intense
]

def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))

def grid():
    """lat/lon of every output pixel centre, rows evenly spaced in Web Mercator."""
    y0, y1 = merc_y(SOUTH), merc_y(NORTH)
    height = int(round(WIDTH * (y1 - y0) / math.radians(EAST - WEST)))
    ys = y1 - (np.arange(height) + 0.5) / height * (y1 - y0)
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)
    lons = WEST + (np.arange(WIDTH) + 0.5) / WIDTH * (EAST - WEST)
    return np.meshgrid(lats, lons, indexing="ij")

def attr(group, name, default=None):
    """ODIM attributes can sit at data, dataset or root level; read the nearest."""
    v = group.attrs.get(name, default)
    if isinstance(v, bytes):
        v = v.decode()
    if isinstance(v, np.ndarray) and v.size == 1:
        v = v.item()
    return v

def find_attr(f, paths, name, default=None):
    for p in paths:
        if p in f and name in f[p].attrs:
            return attr(f[p], name)
    return default

def lowest_sweep(f):
    """Return (dBZ array [rays, bins], elangle deg, rstart m, rscale m) for the lowest scan."""
    best = None
    for ds in [k for k in f.keys() if k.startswith("dataset")]:
        el = find_attr(f, [f"{ds}/where"], "elangle")
        if el is None:
            continue
        for dk in [k for k in f[ds].keys() if k.startswith("data")]:
            q = find_attr(f, [f"{ds}/{dk}/what", f"{ds}/what", "what"], "quantity", "")
            if q not in ("DBZH", "DBZ", "TH", "DBZV"):
                continue
            rank = (float(el), 0 if q in ("DBZH", "DBZ") else 1)
            if best is None or rank < best[0]:
                best = (rank, ds, dk)
    if best is None:
        raise ValueError("no reflectivity found")
    _, ds, dk = best
    p = [f"{ds}/{dk}/what", f"{ds}/what", "what"]
    raw = f[f"{ds}/{dk}/data"][...].astype(np.float32)
    gain = float(find_attr(f, p, "gain", 1.0))
    offset = float(find_attr(f, p, "offset", 0.0))
    nodata = find_attr(f, p, "nodata", None)
    undetect = find_attr(f, p, "undetect", None)
    dbz = raw * gain + offset
    mask = np.zeros(raw.shape, bool)
    if nodata is not None:
        mask |= raw == float(nodata)
    if undetect is not None:
        mask |= raw == float(undetect)
    dbz[mask] = np.nan
    w = [f"{ds}/where", "where"]
    el = float(find_attr(f, w, "elangle"))
    rstart = float(find_attr(f, w, "rstart", 0.0)) * 1000.0  # km -> m
    rscale = float(find_attr(f, w, "rscale"))
    return dbz, el, rstart, rscale

def site(f):
    return float(attr(f["where"], "lat")), float(attr(f["where"], "lon")), float(attr(f["where"], "height", 0))

def project(dbz, el, rstart, rscale, slat, slon, lats, lons):
    """Sample a polar scan at each output pixel (nearest bin)."""
    R = 6371000.0
    # local flat-earth offsets from the radar (fine at these ranges)
    dy = np.radians(lats - slat) * R
    dx = np.radians(lons - slon) * R * math.cos(math.radians(slat))
    ground = np.hypot(dx, dy)
    az = (np.degrees(np.arctan2(dx, dy)) + 360.0) % 360.0
    rng = ground / math.cos(math.radians(el))
    nrays, nbins = dbz.shape
    b = np.floor((rng - rstart) / rscale).astype(np.int64)
    r = np.floor(az / 360.0 * nrays).astype(np.int64) % nrays
    ok = (b >= 0) & (b < nbins) & (ground > NEAR_MASK_M)  # skip clutter right around the radar
    out = np.full(lats.shape, np.nan, np.float32)
    out[ok] = dbz[r[ok], b[ok]]
    return out

def despeckle(dbz, threshold=12, min_neighbours=3):
    """Remove isolated echoes: keep a pixel only if enough of its 8 neighbours also show rain."""
    wet = np.nan_to_num(dbz, nan=-99) >= threshold
    p = np.pad(wet, 1).astype(np.int8)
    n = sum(p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
            for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    out = dbz.copy()
    out[wet & (n < min_neighbours)] = np.nan
    return out

def clutter_mask(out_dir, frames, shape):
    """Spots that show very heavy echoes in at least half of the recent frames are fixed
    clutter (masts, wind turbines), because real rain moves. Returns a boolean mask."""
    stack = []
    for f in frames[-24:]:
        try:
            a = np.array(Image.open(os.path.join(out_dir, f["url"])))
            if a.shape[:2] == shape:
                stack.append(a[..., 3] >= 230)  # very heavy / intense colours
        except Exception:
            pass
    if len(stack) < 8:
        return np.zeros(shape, bool)
    m = np.mean(stack, axis=0) >= 0.5
    p = np.pad(m, 1)
    return np.any([p[1 + dy:p.shape[0] - 1 + dy, 1 + dx:p.shape[1] - 1 + dx]
                   for dy in (-1, 0, 1) for dx in (-1, 0, 1)], axis=0)  # grow by 1 pixel

def colour(dbz):
    img = np.zeros(dbz.shape + (4,), np.uint8)
    v = np.nan_to_num(dbz, nan=-99)
    for lo, rgba in SCALE:
        img[v >= lo] = rgba
    return Image.fromarray(img, "RGBA")

def list_latest():
    html = requests.get(BASE, timeout=30).text
    files = {}
    for m in re.finditer(r'href="(T_PAGZ4([01])_C_EIDB_(\d{14})\.h5)"', html):
        name, which, stamp = m.groups()
        t = datetime.strptime(stamp, "%Y%m%d%H%M%S").replace(tzinfo=timezone.utc)
        slot = int(t.timestamp()) // 300 * 300
        files.setdefault(slot, {})["shannon" if which == "0" else "dublin"] = name
    return files

def main():
    os.makedirs(os.path.join(OUT, "frames"), exist_ok=True)
    idx_path = os.path.join(OUT, "index.json")
    try:
        index = json.load(open(idx_path))
    except Exception:
        index = {"frames": []}
    have = {f["t"]: f for f in index.get("frames", [])}
    now = int(time.time())
    lats, lons = grid()
    files = list_latest()
    cmask = clutter_mask(OUT, [have[t] for t in sorted(have)], lats.shape)
    print(f"clutter mask: {int(cmask.sum())} pixels")
    print(f"{len(files)} slots listed")
    made = 0
    for slot in sorted(files):
        if slot < now - KEEP_SECONDS:
            continue
        got = files[slot]
        prev = have.get(slot)
        if prev and len(prev.get("sites", [])) >= len(got) and prev.get("v") == VERSION:
            continue  # already made with all the radars available
        layers, sites = [], []
        for name_key, fname in sorted(got.items()):
            try:
                data = requests.get(BASE + fname, timeout=60).content
                with h5py.File(io.BytesIO(data), "r") as f:
                    slat, slon, _ = site(f)
                    dbz, el, rstart, rscale = lowest_sweep(f)
                layers.append(project(dbz, el, rstart, rscale, slat, slon, lats, lons))
                sites.append(name_key)
                print(f"  {fname}: el {el:.2f}, {dbz.shape}, rscale {rscale:.0f} m")
            except Exception as e:
                print(f"  skip {fname}: {e}")
        if not layers:
            continue
        merged = np.fmax.reduce(layers) if len(layers) > 1 else layers[0]
        merged = despeckle(merged)
        merged[cmask] = np.nan
        stamp = datetime.fromtimestamp(slot, timezone.utc).strftime("%Y%m%d%H%M")
        colour(merged).save(os.path.join(OUT, "frames", f"{stamp}.png"))
        have[slot] = {"t": slot, "url": f"frames/{stamp}.png", "sites": sites, "v": VERSION}
        made += 1
    keep = {t: f for t, f in have.items() if t >= now - KEEP_SECONDS}
    for fn in os.listdir(os.path.join(OUT, "frames")):
        m = re.match(r"(\d{12})\.png$", fn)
        if m:
            t = int(datetime.strptime(m.group(1), "%Y%m%d%H%M").replace(tzinfo=timezone.utc).timestamp())
            if t not in keep:
                os.remove(os.path.join(OUT, "frames", fn))
    index = {
        "generated": now,
        "bounds": [[SOUTH, WEST], [NORTH, EAST]],
        "frames": [keep[t] for t in sorted(keep)],
        "credit": "Radar: Met Éireann (CC BY 4.0), lowest-elevation reflectivity from Dublin and Shannon, merged by Skycast",
    }
    json.dump(index, open(idx_path, "w"), separators=(",", ":"))
    print(f"made {made} new frame(s); {len(keep)} kept")

if __name__ == "__main__":
    main()
