#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Pre-compute all acoustic data for the static web demo.
Run from repo root:  python3 static_demo/precompute.py
Output:             static_demo/data.json

Two rooms are exported:
  1. Quarter-grid  — from results/rooms/aes_MULTI_qgrid_tr43/  (folder format)
  2. Full-grid     — from results/paper_data/aes_FULLGRID_*.npz (npz format)
"""

import gzip
import json
import numpy as np
from pathlib import Path

# ── Settings ──────────────────────────────────────────────────────────────────
RESULTS  = "results"
OUT      = "static_demo/data.json.gz"
EDC_PTS  = 1000   # points per EDC curve

# ── Quarter-grid: experiments to skip ─────────────────────────────────────────
QG_SKIP = {
    "TREBLE/aes_GA_ism12_abs20_ga",
    "ISM/order100",
    "SDN/sw-2",
    "SDN/sw0",
    "SDN/sw2",
    "SDN/sw4",
}

# ── Full-grid: which .npz keys to keep and how to map them ───────────────────
# npz_key -> (method, param_set, display_label)
NPZ_KEEP = {
    "SDN-Test1":   ("SDN",    "original", "SDN (sw=1, orig.)"),
    "SDN-Test2":   ("SDN",    "sw2",      "SDN (sw=2)"),
    "SDN-Test3":   ("SDN",    "sw3",      "SDN (sw=3)"),
    "SDN-Test4":   ("SDN",    "sw4",      "SDN (sw=4)"),
    "SDN-Test5":   ("SDN",    "sw5",      "SDN (sw=5)"),
    "SDN-Test6":   ("SDN",    "sw6",      "SDN (sw=6)"),
    "SDN-Test7":   ("SDN",    "sw7",      "SDN (sw=7)"),
    "SDN-Test_3":  ("SDN",    "sw-3",     "SDN (sw=-3)"),
    "RIMPY-neg10": ("RIMPY",  "neg10",    "ISM (RIM-Py neg10)"),
    "HO-SDN-N2":   ("HO-SDN", "N2",       "HO-SDN (N=2)"),
    "HO-SDN-N3":   ("HO-SDN", "N3",       "HO-SDN (N=3)"),
}

NPZ_FILES = {
    "Center_Source":      "results/paper_data/aes_FULLGRID_center_source.npz",
    "Lower_Left_Source":  "results/paper_data/aes_FULLGRID_lower_left_source.npz",
    "Top_Middle_Source":  "results/paper_data/aes_FULLGRID_top_middle_source.npz",
    "Upper_Right_Source": "results/paper_data/aes_FULLGRID_upper_right_source.npz",
}

# Quarter-grid human-readable labels (same key format as exp_key)
QG_LABELS = {
    "ISM/order100":      "ISM (PRA, N=100)",
    "ISM/order100_rand": "ISM (rand, N=100)",
    "RIMPY/negref":      "ISM (RIM-Py)",
    "SDN/sw-3":          "SDN (sw=-3)",
    "SDN/sw-1":          "SDN (sw=-1)",
    "SDN/original":      "SDN (sw=1, orig.)",
    "SDN/sw2":           "SDN (sw=2)",
    "SDN/sw3":           "SDN (sw=3)",
    "SDN/sw4":           "SDN (sw=4)",
    "SDN/sw5":           "SDN (sw=5)",
    "SDN/sw6":           "SDN (sw=6)",
    "SDN/sw7":           "SDN (sw=7)",
}

# ── Helpers ───────────────────────────────────────────────────────────────────

def downsample(arr, n_pts):
    idx = np.round(np.linspace(0, len(arr) - 1, n_pts)).astype(int)
    return arr[idx]

def edc_to_json(edc_full, n_pts=EDC_PTS):
    """Downsample a full-res dB EDC to n_pts, clip to [-80, 0]."""
    ds = downsample(edc_full.astype(np.float64), n_pts)
    return np.clip(ds, -80, 0).round(3).tolist()

def rir_to_json(rir_full):
    return rir_full.astype(np.float64).round(6).tolist()

def schroeder_db(rir, n_pts=EDC_PTS):
    """Fallback: compute EDC from RIR via Schroeder backward integration."""
    e   = rir.astype(np.float64) ** 2
    sch = np.cumsum(e[::-1])[::-1]
    db  = 10.0 * np.log10(np.maximum(sch / sch[0], 1e-10))
    return edc_to_json(db, n_pts)

def rt60_from_edc(edc_db_arr, n_pts, duration=1.0):
    t = np.linspace(0, duration, n_pts)
    try:
        i5  = np.where(edc_db_arr <= -5.0)[0][0]
        i35 = np.where(edc_db_arr <= -35.0)[0][0]
        slope = (edc_db_arr[i35] - edc_db_arr[i5]) / (t[i35] - t[i5] + 1e-12)
        return round(-60.0 / slope, 3)
    except (IndexError, ZeroDivisionError):
        return None

def make_time_axes(n_rir, fs=44100, duration=1.0):
    edc_time = np.linspace(0, duration, EDC_PTS).round(5).tolist()
    rir_time = np.linspace(0, duration, n_rir).round(6).tolist()
    return edc_time, rir_time

def compute_c50(rir, fs=44100):
    n = min(int(0.05 * fs), len(rir))
    early = np.sum(rir[:n] ** 2)
    late  = np.sum(rir[n:]  ** 2)
    if late < 1e-20:
        return None
    return round(float(10 * np.log10(early / late)), 3)

def compute_c80(rir, fs=44100):
    n = min(int(0.08 * fs), len(rir))
    early = np.sum(rir[:n] ** 2)
    late  = np.sum(rir[n:]  ** 2)
    if late < 1e-20:
        return None
    return round(float(10 * np.log10(early / late)), 3)

def _rmse_arr(a, b, n):
    """RMSE of first n samples of two lists/arrays."""
    a = np.asarray(a[:n], dtype=np.float64)
    b = np.asarray(b[:n], dtype=np.float64)
    return float(np.sqrt(np.mean((a - b) ** 2)))

def schroeder_full(rir):
    """Full-resolution Schroeder EDC in dB (no downsampling)."""
    e   = rir.astype(np.float64) ** 2
    sch = np.cumsum(e[::-1])[::-1]
    return 10.0 * np.log10(np.maximum(sch / sch[0], 1e-10))

def compute_rms_paper(edc1, edc2, range_ms=50, fs=44100):
    """RMSE matching the paper's compute_RMS(skip_initial_zeros=True, range=50).
    Aligns to the earliest non-zero sample, then takes a range_ms window."""
    thresh = 1e-12
    onset  = min(int(np.argmax(np.abs(edc1) > thresh)),
                 int(np.argmax(np.abs(edc2) > thresh)))
    e1, e2 = edc1[onset:], edc2[onset:]
    Lwin   = int(range_ms * 1e-3 * fs)
    e1, e2 = e1[:Lwin], e2[:Lwin]
    n      = min(len(e1), len(e2))
    if n == 0:
        return None
    return float(np.sqrt(np.mean((e1[:n] - e2[:n]) ** 2)))

# ── Room 1: Quarter-grid (folder format) ─────────────────────────────────────

def load_quarter_grid():
    project_dir = Path(RESULTS) / "rooms" / "aes_MULTI_qgrid_tr43"

    with open(Path(RESULTS) / "rooms" / "room_info_aes.json") as f:
        ri = json.load(f)
    p = ri["parameters"]
    room = {"width": p["width"], "depth": p["depth"], "height": p["height"],
            "absorption": p.get("absorption", 0.2), "display_name": ri.get("display_name", "AES Room")}

    raw = {}      # src_label -> rec_idx -> exp_key -> data
    src_pos = {}
    rec_pos = None

    src_dirs = sorted(d for d in project_dir.iterdir()
                      if d.is_dir() and not d.name.startswith('.'))
    for src_dir in src_dirs:
        src = src_dir.name
        raw[src] = {}

        for meth_dir in sorted(d for d in src_dir.iterdir()
                               if d.is_dir() and not d.name.startswith('.')):
            method = meth_dir.name
            for param_dir in sorted(d for d in meth_dir.iterdir()
                                    if d.is_dir() and not d.name.startswith('.')):
                ps    = param_dir.name
                exp_key = f"{method}/{ps}"
                if exp_key in QG_SKIP:
                    continue
                cfg_p = param_dir / "config.json"
                rirs_p = param_dir / "rirs.npy"
                if not (cfg_p.exists() and rirs_p.exists()):
                    continue

                with open(cfg_p) as f:
                    cfg = json.load(f)
                rirs = np.load(rirs_p)
                fs   = cfg.get("fs", 44100)

                if src not in src_pos:
                    src_pos[src] = cfg["source"]["position"]
                if rec_pos is None:
                    rec_pos = [r["position"] for r in cfg["receivers"]]

                label = QG_LABELS.get(exp_key, exp_key)
                ids   = [r.get("experiment_id") for r in cfg.get("receivers", [])]

                n_rir = rirs.shape[1]
                print(f"  QG  {src:25s}  {exp_key:35s}  {rirs.shape[0]} rec")
                for i in range(rirs.shape[0]):
                    edc = schroeder_db(rirs[i])
                    edc_arr = np.array(edc)
                    raw[src].setdefault(i, {})[exp_key] = {
                        "id":        ids[i] if i < len(ids) else None,
                        "label":     label,
                        "method":    method,
                        "param_set": ps,
                        "rt60":      rt60_from_edc(edc_arr, EDC_PTS),
                        "c50":       compute_c50(rirs[i], fs),
                        "c80":       compute_c80(rirs[i], fs),
                        "edc":       edc,
                        "edc_full":  schroeder_full(rirs[i]),   # full-res, for RMSE only
                        "rir":       rir_to_json(rirs[i]),
                    }

    return _pack_room(raw, src_pos, rec_pos, room, "quarter_grid", "AES — Quarter Grid", n_rir,
                      ref_exp_key="RIMPY/negref")


# ── Room 2: Full-grid (.npz format) ──────────────────────────────────────────

def load_full_grid():
    with open(Path(RESULTS) / "rooms" / "room_info_aes.json") as f:
        ri = json.load(f)
    p = ri["parameters"]
    room = {"width": p["width"], "depth": p["depth"], "height": p["height"],
            "absorption": p.get("absorption", 0.2), "display_name": ri.get("display_name", "AES Room")}

    raw = {}
    src_pos = {}
    rec_pos = None

    for src_label, npz_path in sorted(NPZ_FILES.items()):
        p = Path(npz_path)
        if not p.exists():
            print(f"  WARNING: {npz_path} not found, skipping")
            continue

        d   = np.load(npz_path, allow_pickle=True)
        fs  = int(d["Fs"])
        rec_positions = d["receiver_positions"].tolist()
        source_position = d["source_pos"].tolist()

        if rec_pos is None:
            rec_pos = rec_positions
        if src_label not in src_pos:
            src_pos[src_label] = source_position

        raw[src_label] = {}

        for npz_key, (method, ps, label) in NPZ_KEEP.items():
            edc_key = f"edcs_{npz_key}"
            rir_key = f"rirs_{npz_key}"
            rt60_key = f"rt60s_{npz_key}"

            if edc_key not in d:
                print(f"  FG   {src_label:25s}  {npz_key:20s}  NOT FOUND, skipping")
                continue

            edcs  = d[edc_key]   # (16, T)
            rirs  = d[rir_key]   # (16, 44100)
            rt60s = d[rt60_key]  # (16,)
            exp_key = f"{method}/{ps}"
            n_rir = rirs.shape[1]

            print(f"  FG   {src_label:25s}  {npz_key:20s} -> {exp_key:25s}  {edcs.shape[0]} rec")
            for i in range(edcs.shape[0]):
                raw[src_label].setdefault(i, {})[exp_key] = {
                    "id":        None,
                    "label":     label,
                    "method":    method,
                    "param_set": ps,
                    "rt60":      round(float(rt60s[i]), 3) if np.isfinite(rt60s[i]) else None,
                    "c50":       compute_c50(rirs[i], fs),
                    "c80":       compute_c80(rirs[i], fs),
                    "edc":       edc_to_json(edcs[i]),
                    "edc_full":  edcs[i],   # full-res from npz, for RMSE only
                    "rir":       rir_to_json(rirs[i]),
                }

    return _pack_room(raw, src_pos, rec_pos, room, "full_grid", "AES — Full Grid", n_rir,
                      ref_exp_key="RIMPY/neg10")


# ── Shared packing helper ─────────────────────────────────────────────────────

def _pack_room(raw, src_pos, rec_pos, room, room_id, display_name, n_rir=44100, ref_exp_key=None):
    src_labels = sorted(src_pos.keys())
    n_rec      = len(rec_pos)
    edc_time, rir_time = make_time_axes(n_rir)

    # Collect all exp_keys and sort by canonical display order
    _ORDER = [
        'ISM/order100', 'ISM/order100_rand',   # ISM first
        'RIMPY/negref', 'RIMPY/neg10',          # RIM-Py (grouped with ISM)
        'SDN/original',                                        # SDN original (sw=1)
        'SDN/sw-3', 'SDN/sw-1',                               # SW-SDN negative
        'SDN/sw2', 'SDN/sw3', 'SDN/sw4', 'SDN/sw5', 'SDN/sw6', 'SDN/sw7',  # SW-SDN positive
        'HO-SDN/N2', 'HO-SDN/N3',                            # HO-SDN last
    ]
    exp_keys = []
    for src in src_labels:
        for rec in raw.get(src, {}).values():
            for k in rec:
                if k not in exp_keys:
                    exp_keys.append(k)
    exp_keys.sort(key=lambda k: _ORDER.index(k) if k in _ORDER else 99)

    # Pre-compute per-(src, exp_key) aggregates across all receivers.
    # RMSE uses full-resolution EDCs + skip_initial_zeros to match the paper's compute_RMS.
    agg = {}  # (src, ek) -> dict of mean/std values
    for src in src_labels:
        ref_edcs_full = ([raw.get(src, {}).get(ri, {}).get(ref_exp_key, {}).get('edc_full')
                          for ri in range(n_rec)]
                         if (ref_exp_key and ref_exp_key in exp_keys) else [None] * n_rec)
        for ek in exp_keys:
            is_ref = (ek == ref_exp_key)
            # RMSE vs ISM reference — full-res + onset alignment (matches paper)
            rmses = []
            if not is_ref and ref_exp_key and ref_exp_key in exp_keys:
                for ri in range(n_rec):
                    re = ref_edcs_full[ri]
                    ee = raw.get(src, {}).get(ri, {}).get(ek, {}).get('edc_full')
                    if re is not None and ee is not None:
                        v = compute_rms_paper(re, ee, range_ms=50, fs=44100)
                        if v is not None:
                            rmses.append(v)
            # C50 / C80 absolute errors vs ISM reference, RT60 raw values
            has_ref = (ref_exp_key and ref_exp_key in exp_keys and not is_ref)
            c50_errs, c80_errs = [], []
            if has_ref:
                for ri in range(n_rec):
                    ref_c50 = raw.get(src, {}).get(ri, {}).get(ref_exp_key, {}).get('c50')
                    ref_c80 = raw.get(src, {}).get(ri, {}).get(ref_exp_key, {}).get('c80')
                    exp_c50 = raw.get(src, {}).get(ri, {}).get(ek, {}).get('c50')
                    exp_c80 = raw.get(src, {}).get(ri, {}).get(ek, {}).get('c80')
                    if ref_c50 is not None and exp_c50 is not None:
                        c50_errs.append(abs(exp_c50 - ref_c50))
                    if ref_c80 is not None and exp_c80 is not None:
                        c80_errs.append(abs(exp_c80 - ref_c80))
            rt60s = [v for ri in range(n_rec)
                     if (v := raw.get(src, {}).get(ri, {}).get(ek, {}).get('rt60')) is not None]
            agg[(src, ek)] = {
                'mean_rmse50': round(float(np.mean(rmses)),     2) if rmses          else None,
                'std_rmse50':  round(float(np.std(rmses)),      2) if len(rmses)>1   else None,
                'mean_c50':    round(float(np.mean(c50_errs)),  2) if c50_errs       else None,
                'std_c50':     round(float(np.std(c50_errs)),   2) if len(c50_errs)>1 else None,
                'mean_c80':    round(float(np.mean(c80_errs)),  2) if c80_errs       else None,
                'std_c80':     round(float(np.std(c80_errs)),   2) if len(c80_errs)>1 else None,
                'mean_rt60':   round(float(np.mean(rt60s)),     2) if rt60s          else None,
                'std_rt60':    round(float(np.std(rt60s)),      2) if len(rt60s)>1   else None,
            }

    positions = []
    for si, src in enumerate(src_labels):
        for ri in range(n_rec):
            experiments = []
            for ek in exp_keys:
                exp = raw.get(src, {}).get(ri, {}).get(ek)
                if exp:
                    exp = dict(exp)  # shallow copy so we don't mutate raw
                    exp.pop('edc_full', None)   # full-res only needed for Python RMSE, not JSON
                    exp.update(agg.get((src, ek), {}))
                    experiments.append(exp)
            positions.append({
                "source_label": src,
                "source_idx":   si,
                "receiver_idx": ri,
                "experiments":  experiments,
            })

    return {
        "id":           room_id,
        "display_name": display_name,
        "room":         room,
        "edc_time":     edc_time,
        "rir_time":     rir_time,
        "sources":      [{"label": l, "position": src_pos[l]} for l in src_labels],
        "receivers":    rec_pos,
        "exp_keys":     exp_keys,
        "positions":    positions,
    }


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    # Quarter-grid commented out to keep data.json small for deployment
    # print("=== Quarter-grid ===")
    # qg = load_quarter_grid()

    print("=== Full-grid ===")
    fg = load_full_grid()

    out = {"rooms": [fg]}

    p_out = Path(OUT)
    p_out.parent.mkdir(exist_ok=True)
    with gzip.open(p_out, 'wt', encoding='utf-8') as f:
        json.dump(out, f, separators=(',', ':'))

    mb = p_out.stat().st_size / 1e6
    print(f"\n=> {p_out}  ({mb:.1f} MB)")
    for r in out["rooms"]:
        print(f"   [{r['display_name']}]  "
              f"{len(r['sources'])} src x {len(r['receivers'])} rec  "
              f"x {len(r['exp_keys'])} methods")
        print(f"     methods: {r['exp_keys']}")

if __name__ == "__main__":
    main()
