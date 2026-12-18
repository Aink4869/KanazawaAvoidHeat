"""木漏れ日を考えた日陰の強さ（0〜1）。建物の影=1、木の影=1−τ、日なた=0。

τ はすき間モデル τ=(1−f)+f·τ_leaf。f は影を落とした樹冠の樹冠率（夏補正済み）で、
木の影の各マスから太陽の方向へ樹高ぶんさかのぼって最も茂った値を取る。
経路探索の日陰マスクは変えず、画面に出す日陰率だけに使う。
"""
from __future__ import annotations

import json
import math
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import numpy as np

TAU_LEAF = 0.085
F_NO_CROWN = 0.55
TREE_H_M = 14.9
_JST = timezone(timedelta(hours=9))
_CANOPY: dict | None = None
_CACHE: dict = {}


def _load_canopy(folder: Path):
    global _CANOPY
    path = Path(folder) / "canopy_summer.npz"
    if _CANOPY is not None and _CANOPY["path"] == str(path):
        return _CANOPY
    if not path.is_file():
        return None
    z = np.load(path)
    meta_path = path.with_suffix(".json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    _CANOPY = {
        "path": str(path),
        "fcan": z["fcan_q200"].astype(np.float32) / 200.0,
        "tau_leaf": float(meta.get("tau_leaf", TAU_LEAF)),
    }
    return _CANOPY


def _sun(when: date, hour: int, lat: float, lon: float) -> tuple[float, float]:
    import pandas as pd
    import pvlib

    ts = pd.Timestamp(datetime(when.year, when.month, when.day, hour, tzinfo=_JST))
    s = pvlib.solarposition.get_solarposition(ts, lat, lon)
    return float(s["azimuth"].iloc[0]), 90.0 - float(s["apparent_zenith"].iloc[0])


def _source_density(tree, fcan, az, elev, cx, cy, h):
    ny, nx = fcan.shape
    rr, cc = np.where(tree)
    best = fcan[rr, cc].copy()
    if elev > 0.5:
        L = h / math.tan(math.radians(elev)) + 2.0
        dx, dy = math.sin(math.radians(az)), math.cos(math.radians(az))
        step = min(cx, cy) * 0.5
        for k in range(1, int(L / step) + 1):
            t = k * step
            c2 = np.round(cc + t * dx / cx).astype(int)
            r2 = np.round(rr - t * dy / cy).astype(int)
            ok = (r2 >= 0) & (r2 < ny) & (c2 >= 0) & (c2 < nx)
            v = np.zeros_like(best)
            v[ok] = fcan[r2[ok], c2[ok]]
            best = np.maximum(best, v)
    return rr, cc, np.where(best > 0, best, F_NO_CROWN)


def shade_score_grid(
    folder: Path,
    building: np.ndarray,
    tree: np.ndarray,
    when: date,
    hour: int,
    bounds: tuple[float, float, float, float],
    tree_h_m: float = TREE_H_M,
):
    """(score, info)。夏補正樹冠のファイルが無ければ (None, None)。"""
    can = _load_canopy(folder)
    if can is None or can["fcan"].shape != building.shape:
        return None, None
    key = (when.isoformat(), int(hour))
    if key in _CACHE:
        return _CACHE[key]
    xmin, xmax, ymin, ymax = bounds
    ny, nx = building.shape
    cx, cy = (xmax - xmin) / nx, (ymax - ymin) / ny
    from pyproj import Transformer

    lon, lat = Transformer.from_crs("EPSG:6670", "EPSG:4326", always_xy=True).transform(
        (xmin + xmax) / 2, (ymin + ymax) / 2
    )
    az, el = _sun(when, int(hour), lat, lon)
    bl = building > 0
    tr = (tree > 0) & ~bl
    score = bl.astype(np.float32)
    rr, cc, f = _source_density(tr, can["fcan"], az, el, cx, cy, tree_h_m)
    tau = (1.0 - f) + f * can["tau_leaf"]
    score[rr, cc] = 1.0 - tau
    info = {
        "model": "すき間モデル（夏補正樹冠・金沢の街路樹）",
        "tau_leaf": can["tau_leaf"],
        "sun_azimuth_deg": round(az, 1),
        "sun_elevation_deg": round(el, 1),
        "tree_shade_cells": int(tr.sum()),
        "tree_shade_mean_score": round(float(score[rr, cc].mean()), 3) if len(rr) else None,
    }
    if len(_CACHE) > 32:
        _CACHE.clear()
    _CACHE[key] = (score, info)
    return score, info
