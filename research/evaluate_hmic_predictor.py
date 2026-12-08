"""
Does a receiver-side term improve the geometric predictor?

  1-term (paper Eq. 34, alpha_t = 0.2):  c = a + b*H_src_norm
  2-term (candidate):                    c = a + b*H_src_norm + g*H_mic_norm

Both are fitted on TRAIN_DATASET's per-pair optimal_c, then applied unchanged to
each test dataset. EDC-RMSE is recomputed with fast SDN against the cached RIMPY
reference, so the comparison is in the same metric space as the paper's tables.

H_mic_norm is the receiver analogue of H_src_norm: harmonic mean of the mic's six
wall distances, normalised by V^(1/3).

Usage:
    python3 research/evaluate_hmic_predictor.py                 # all datasets
    python3 research/evaluate_hmic_predictor.py mcfix_a0.2 mcfix_a0.4
"""

from __future__ import annotations

import os
import sys
import json
import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
if _project_root not in sys.path:
    sys.path.append(_project_root)

import geometry
from analysis import analysis as an
from deprecated import wall_proximity
from rir_calculators import calculate_sdn_rir_fast, rir_normalisation, enable_basis_disk_cache
from research.validate_c_predictor import _rimpy_cache_paths, MC_EXPERIMENT_ROOT

ERR_DURATION_MS = 50
C_BOUNDS = (1.0, 7.0)
TRAIN_DATASET = "mcfix_a0.2"          # alpha_t = 0.2, the adopted training level
ALL_DATASETS = ["mcfix_a0.05", "mcfix_a0.1", "mcfix_a0.2",
                "mcfix_a0.3", "mcfix_a0.4", "mcfix_a0.5", "mcfix_a0.6"]

# Second regressor added on top of H_src_norm: "H_mic" or "d_sm"
SECOND_METRIC = os.environ.get("SECOND_METRIC", "H_mic")


def load_metrics(dataset: str, metric: str = None):
    """Return (records, H_src_norm, second_metric, optimal_c)."""
    metric = metric or SECOND_METRIC
    with open(os.path.join(MC_EXPERIMENT_ROOT, dataset, "results.json")) as f:
        recs = json.load(f)
    H, M, C = [], [], []
    for r in recs:
        w, d, h = r["room_dims"]
        L = float(r["char_len"])
        if metric == "d_sm":
            m = float(r["src_mic_dist_norm"])
        else:
            mx, my, mz = r["mic_pos"]
            m = wall_proximity.harmonic_mean(
                wall_proximity.get_wall_distances(mx, my, mz, w, d, h)) / L
        H.append(r["h_src_norm"]); M.append(m); C.append(r["optimal_c"])
    return recs, np.array(H), np.array(M), np.array(C)


def fit(X, y):
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    r2 = 1.0 - np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)
    return beta, r2


def rmse_at_c(rec, c_value):
    """EDC-RMSE of SW-SDN at the given c against this pair's cached RIMPY reference."""
    w, d, h = rec["room_dims"]
    src = tuple(rec["src_pos"]); mic = tuple(rec["mic_pos"])
    absorption = float(rec.get("absorption", 0.2))
    reflection = float(np.sqrt(1.0 - absorption))
    Fs = int(rec.get("Fs", 44100))
    duration = float(rec.get("duration_s", 1.0))

    room_params = {
        "width": w, "depth": d, "height": h,
        "absorption": absorption, "reflection": reflection,
        "source x": src[0], "source y": src[1], "source z": src[2],
        "mic x": mic[0], "mic y": mic[1], "mic z": mic[2],
    }
    room = geometry.Room(w, d, h)
    impulse = geometry.Source.generate_signal("dirac", int(Fs * duration))
    room.set_source(*src, signal=impulse["signal"], Fs=Fs)
    room.set_microphone(*mic)
    room.wallAttenuation = [reflection] * 6

    rir_path, _ = _rimpy_cache_paths(
        os.path.join(MC_EXPERIMENT_ROOT, rec["_dataset"], "rimpy_cache"),
        tuple(rec["room_dims"]), src, mic, duration, Fs,
        reflection_sign=-1, rand_dist=0.1, absorption=absorption)
    if not os.path.exists(rir_path):
        raise FileNotFoundError(f"missing cached RIMPY reference: {rir_path}")
    ref_edc, _, _ = an.compute_edc(
        rir_normalisation(np.load(rir_path), room, Fs, normalize_to_first_impulse=True)["single_rir"],
        Fs, plot=False)

    cfg = {"enabled": True, "calculator": "sdn", "label": "SDN",
           "cache_label": f"hmic_{rec.get('run_key', rec.get('run_id'))}",
           "flags": {"specular_source_injection": True, "source_weighting": float(c_value)}}
    _, rir, _, _ = calculate_sdn_rir_fast(room_params, "HMicEval", room, duration, Fs, cfg)
    edc, _, _ = an.compute_edc(
        rir_normalisation(rir, room, Fs, normalize_to_first_impulse=True)["single_rir"],
        Fs, plot=False)
    return float(an.compute_RMS(edc, ref_edc, range=int(ERR_DURATION_MS), Fs=Fs,
                                skip_initial_zeros=True, normalize_by_active_length=True))


def main(datasets):
    enable_basis_disk_cache()

    # ---- fit both models on the training level ----
    _, H, M, C = load_metrics(TRAIN_DATASET)
    one = np.ones_like(H)
    b1, r2_1 = fit(np.column_stack([one, H]), C)
    b2, r2_2 = fit(np.column_stack([one, H, M]), C)
    print(f"TRAIN = {TRAIN_DATASET}   second metric = {SECOND_METRIC}")
    print(f"  1-term: c = {b1[0]:+.3f} {b1[1]:+.3f}*H_src                 R2={r2_1:.3f}")
    print(f"  2-term: c = {b2[0]:+.3f} {b2[1]:+.3f}*H_src {b2[2]:+.3f}*{SECOND_METRIC}   R2={r2_2:.3f}")

    print(f"\n{'dataset':>12}{'1-term':>10}{'2-term':>10}{'improve':>10}{'optimum':>10}")
    rows = []
    for ds in datasets:
        recs, Ht, Mt, Ct = load_metrics(ds)
        o = np.ones_like(Ht)
        c1 = np.clip(np.column_stack([o, Ht]) @ b1, *C_BOUNDS)
        c2 = np.clip(np.column_stack([o, Ht, Mt]) @ b2, *C_BOUNDS)
        e1, e2, eo = [], [], []
        for i, rec in enumerate(recs):
            rec["_dataset"] = ds
            e1.append(rmse_at_c(rec, c1[i]))
            e2.append(rmse_at_c(rec, c2[i]))
            eo.append(float(rec["min_rmse"]))
        m1, m2, mo = float(np.mean(e1)), float(np.mean(e2)), float(np.mean(eo))
        rows.append({"dataset": ds, "rmse_1term": m1, "rmse_2term": m2, "rmse_optimum": mo})
        print(f"{ds:>12}{m1:>10.4f}{m2:>10.4f}{m1 - m2:>+10.4f}{mo:>10.4f}")

    if len(rows) > 1:
        a1 = float(np.mean([r["rmse_1term"] for r in rows]))
        a2 = float(np.mean([r["rmse_2term"] for r in rows]))
        ao = float(np.mean([r["rmse_optimum"] for r in rows]))
        print(f"{'MEAN':>12}{a1:>10.4f}{a2:>10.4f}{a1 - a2:>+10.4f}{ao:>10.4f}")

    out = os.path.join(MC_EXPERIMENT_ROOT, f"predictor2term_{SECOND_METRIC}_comparison.json")
    with open(out, "w") as f:
        json.dump({"train": TRAIN_DATASET, "second_metric": SECOND_METRIC,
                   "coef_1term": b1.tolist(), "coef_2term": b2.tolist(),
                   "r2_1term": r2_1, "r2_2term": r2_2, "rows": rows}, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main(sys.argv[1:] or ALL_DATASETS)
