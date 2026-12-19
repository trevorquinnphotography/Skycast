#!/usr/bin/env python3
"""Hourly forecast map images (cloud, rain, wind) for Ireland and Britain from DWD's ICON-EU model.

Data: Deutscher Wetterdienst (DWD) open data, ICON-EU (~7 km), CC BY 4.0.
https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/<VAR>/r/<run>/s/PT<HHH>H00M.grib2

Run after each new model run (every 3 h). Writes into OUT:
  model/cloud/<YYYYMMDDHH>.png, model/rain/..., model/wind/..., model/index.json
"""
import io, json, math, os, shutil, sys, time
from datetime import datetime, timedelta, timezone

import numpy as np
import pygrib
import requests
from PIL import Image, ImageDraw

BASE = "https://opendata.dwd.de/weather/nwp/v1/m/icon-eu/p/{var}/r/{run}/s/PT{step:03d}H00M.grib2"
OUT = sys.argv[1] if len(sys.argv) > 1 else "out"
SOUTH, NORTH, WEST, EAST = 49.0, 60.0, -13.5, 3.0
WIDTH = 620
HOURS_AHEAD = 36
VARS = ["CLCT", "TOT_PREC", "U_10M", "V_10M"]
S = requests.Session()


def merc_y(lat):
    return math.log(math.tan(math.pi / 4 + math.radians(lat) / 2))


def out_grid():
    y0, y1 = merc_y(SOUTH), merc_y(NORTH)
    h = int(round(WIDTH * (y1 - y0) / math.radians(EAST - WEST)))
    ys = y1 - (np.arange(h) + 0.5) / h * (y1 - y0)
    lats = np.degrees(2 * np.arctan(np.exp(ys)) - math.pi / 2)
    lons = WEST + (np.arange(WIDTH) + 0.5) / WIDTH * (EAST - WEST)
    return np.meshgrid(lats, lons, indexing="ij")


def url(var, run, step):
    return BASE.format(var=var, run=run.strftime("%Y-%m-%dT%H:%M"), step=step)


def latest_run():
    """Newest run (every 3 h) whose last needed step exists for every variable."""
    now = datetime.now(timezone.utc).replace(minute=0, second=0, microsecond=0)
    t = now - timedelta(hours=now.hour % 3)
    for _ in range(6):
        need = max(1, int((now - t).total_seconds() // 3600) + HOURS_AHEAD)
        need = min(need, 51)
        if all(S.head(url(v, t, need), timeout=20).status_code == 200 for v in VARS):
            return t
        t -= timedelta(hours=3)
    return None


GRID_INFO = {}


def fetch_values(var, run, step):
    r = S.get(url(var, run, step), timeout=60)
    r.raise_for_status()
    tmp = f"/tmp/{var}_{step}.grib2"
    open(tmp, "wb").write(r.content)
    grbs = pygrib.open(tmp)
    g = grbs.message(1)
    vals = np.ma.filled(np.asarray(g.values, dtype=np.float32), np.nan).ravel()
    info = (g.gridType, getattr(g, "units", "?"))
    grbs.close()
    os.remove(tmp)
    return vals, info


def setup_grid(run, lats, lons):
    """ICON-EU files use the model's triangular (unstructured) grid. Read every cell's centre
    (CLAT/CLON) and, for each output pixel, find the 4 nearest cells and their weights."""
    from scipy.spatial import cKDTree
    clat, info = fetch_values("CLAT", run, 0)
    clon, _ = fetch_values("CLON", run, 0)
    if np.nanmax(np.abs(clat)) < 3.2:  # radians
        clat, clon = np.degrees(clat), np.degrees(clon)
    clon = np.where(clon > 180, clon - 360, clon)
    keep = np.where((clat > SOUTH - 1) & (clat < NORTH + 1) & (clon > WEST - 2) & (clon < EAST + 2))[0]
    print(f"grid {info[0]}: {clat.size} cells, {keep.size} in area")
    k = math.cos(math.radians((SOUTH + NORTH) / 2))
    GRID_INFO.update(tree=cKDTree(np.c_[clat[keep], clon[keep] * k]), keep=keep, k=k, n=clat.size)
    GRID_INFO.update(zip(("idx", "w", "shape"), weights(lats, lons)))


def weights(lats, lons):
    d, i = GRID_INFO["tree"].query(np.c_[lats.ravel(), lons.ravel() * GRID_INFO["k"]], k=4)
    w = 1 / np.maximum(d, 1e-6) ** 2
    w /= w.sum(1, keepdims=True)
    return GRID_INFO["keep"][i], w.astype(np.float32), lats.shape


def read(var, run, step):
    vals, info = fetch_values(var, run, step)
    if vals.size != GRID_INFO["n"]:
        raise ValueError(f"{var}: {vals.size} values, grid has {GRID_INFO['n']}")
    return vals


def sample(field, lats=None, lons=None, m=None):
    """Inverse-distance blend of the 4 nearest model cells at each output pixel."""
    idx, w, shape = m or (GRID_INFO["idx"], GRID_INFO["w"], GRID_INFO["shape"])
    return np.nansum(field[idx] * w, 1).reshape(shape).astype(np.float32)


# Numbers for the wind map when zoomed in: every 0.1 degrees, row 0 = north
PSTEP = 0.1


def pts_grid():
    la = NORTH - PSTEP / 2 - np.arange(int(round((NORTH - SOUTH) / PSTEP))) * PSTEP
    lo = WEST + PSTEP / 2 + np.arange(int(round((EAST - WEST) / PSTEP))) * PSTEP
    return np.meshgrid(la, lo, indexing="ij")


def ints(a):
    return [int(x) for x in np.rint(np.nan_to_num(a, nan=0)).ravel()]


def cloud_img(c):
    c = np.nan_to_num(c, nan=0.0)
    a = np.clip((c - 8) / 92, 0, 1) ** 0.8 * 235
    g = 252 - np.clip((c - 80) / 20, 0, 1) * 40
    img = np.stack([g, g, np.minimum(255, g + 4), a], -1).astype(np.uint8)
    return Image.fromarray(img, "RGBA")


RAIN = [(0.1, (158, 202, 225, 150)), (0.5, (107, 174, 214, 170)), (1, (66, 146, 198, 190)),
        (2, (33, 113, 181, 205)), (4, (8, 81, 156, 215)), (8, (84, 39, 143, 225)), (16, (200, 30, 120, 235))]
WIND = [(0, (120, 198, 121, 90)), (10, (173, 221, 142, 115)), (20, (255, 235, 120, 130)), (30, (253, 174, 97, 140)),
        (40, (244, 109, 67, 155)), (55, (215, 48, 39, 165)), (75, (150, 30, 120, 180))]


def banded(v, scale):
    v = np.nan_to_num(v, nan=-1)
    img = np.zeros(v.shape + (4,), np.uint8)
    for lo, rgba in scale:
        img[v >= lo] = rgba
    return Image.fromarray(img, "RGBA")


def wind_img(u, v):
    spd = np.hypot(u, v) * 3.6
    im = banded(spd, WIND)
    d = ImageDraw.Draw(im)
    step = 44
    for y in range(step // 2, im.height, step):
        for x in range(step // 2, im.width, step):
            uu, vv = float(u[y, x]), float(v[y, x])
            s = math.hypot(uu, vv)
            if not s == s or s < 0.5:
                continue
            dx, dy = uu / s, -vv / s  # screen coords: y grows downwards
            L = 13
            x1, y1, x0, y0 = x + dx * L / 2, y + dy * L / 2, x - dx * L / 2, y - dy * L / 2
            px, py = -dy, dx
            head = [(x1, y1), (x1 - dx * 6 + px * 4, y1 - dy * 6 + py * 4), (x1 - dx * 6 - px * 4, y1 - dy * 6 - py * 4)]
            for w, col in ((4, (255, 255, 255, 230)), (2, (20, 20, 20, 255))):
                d.line([(x0, y0), (x1 - dx * 4, y1 - dy * 4)], fill=col, width=w)
            d.polygon(head, fill=(20, 20, 20, 255), outline=(255, 255, 255, 230))
    return im


def save(im, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    # 64-colour palette with transparency: same look, a fraction of the size for phones
    im.quantize(colors=64, method=Image.Quantize.FASTOCTREE).save(path)


def main():
    idx_path = os.path.join(OUT, "model", "index.json")
    try:
        old = json.load(open(idx_path))
    except Exception:
        old = {}
    run = latest_run()
    if run is None:
        print("no complete ICON-EU run found")
        return
    run_id = run.strftime("%Y%m%d%H")
    if old.get("run") == run_id and old.get("v") == 3:
        print(f"run {run_id} already done")
        return
    print(f"processing ICON-EU run {run_id}")
    now = datetime.now(timezone.utc)
    first = max(0, int((now - run).total_seconds() // 3600) - 1)
    last = min(51, first + HOURS_AHEAD + 1)
    tmpdir = os.path.join(OUT, "model_new")
    shutil.rmtree(tmpdir, ignore_errors=True)
    lats, lons = out_grid()
    setup_grid(run, lats, lons)
    plat, plon = pts_grid()
    pm = weights(plat, plon)
    frames, prev_prec = [], None
    for step in range(first, last + 1):
        t = run + timedelta(hours=step)
        try:
            f = {v: read(v, run, step) for v in VARS}
            prec0 = read("TOT_PREC", run, step - 1) if (prev_prec is None and step > 0) else prev_prec
        except Exception as e:
            print(f"  step {step}: {e}")
            prev_prec = None
            continue
        stamp = t.strftime("%Y%m%d%H")
        cloud = sample(f["CLCT"], lats, lons)
        prec = f["TOT_PREC"]
        hourly = sample(prec - prec0, lats, lons) if prec0 is not None else np.zeros_like(cloud)
        prev_prec = prec
        u, v = sample(f["U_10M"], lats, lons), sample(f["V_10M"], lats, lons)
        save(cloud_img(cloud), f"{tmpdir}/cloud/{stamp}.png")
        save(banded(hourly, RAIN), f"{tmpdir}/rain/{stamp}.png")
        save(wind_img(u, v), f"{tmpdir}/wind/{stamp}.png")
        # km/h: average wind, and the strongest gust in the hour (VMAX_10M) where available
        pts = {"s": ints(np.hypot(sample(f["U_10M"], m=pm), sample(f["V_10M"], m=pm)) * 3.6)}
        try:
            if step > 0:
                pts["g"] = ints(sample(read("VMAX_10M", run, step), m=pm) * 3.6)
        except Exception as e:
            print(f"  step {step}: no gusts ({e})")
        os.makedirs(f"{tmpdir}/pts", exist_ok=True)
        json.dump(pts, open(f"{tmpdir}/pts/{stamp}.json", "w"), separators=(",", ":"))
        frames.append({"t": int(t.timestamp()), "cloud": f"model/cloud/{stamp}.png",
                       "rain": f"model/rain/{stamp}.png", "wind": f"model/wind/{stamp}.png",
                       "pts": f"model/pts/{stamp}.json"})
        print(f"  step {step} -> {stamp}: cloud {np.nanmean(cloud):.0f}%, max rain {np.nanmax(hourly):.1f} mm")
    if not frames:
        print("nothing made")
        return
    index = {"v": 3, "run": run_id, "generated": int(time.time()), "bounds": [[SOUTH, WEST], [NORTH, EAST]],
             "pts": {"n": NORTH, "w": WEST, "step": PSTEP, "rows": int(plat.shape[0]), "cols": int(plat.shape[1])},
             "frames": frames,
             "credit": "Forecast: Deutscher Wetterdienst (DWD) ICON-EU open data (CC BY 4.0), rendered by Skycast"}
    json.dump(index, open(os.path.join(tmpdir, "index.json"), "w"), separators=(",", ":"))
    shutil.rmtree(os.path.join(OUT, "model"), ignore_errors=True)
    os.rename(tmpdir, os.path.join(OUT, "model"))
    print(f"made {len(frames)} hourly frames from run {run_id}")


if __name__ == "__main__":
    main()
