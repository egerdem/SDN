"""
Mic-side analogue of the Fig. 8b (c_A) experiment, with random source-injection direction.

Setup (same geometry as `aes_fullgrid_7src_3Ddiagonal`: 7 3-D-diagonal sources x 16 receivers,
Room A), for every source-receiver pair:

  source injection : one-parameter family, c FIXED by the legacy H_src rule (paper Eq. 33),
                     with the dominant direction assigned RANDOMLY (collision-free derangement,
                     one fixed map per seed)
  mic extraction   : same one-parameter family on the collection side, m OPTIMISED
                     (mic-side fast method)

Then fits m* against H_src, i.e. the mic-side counterpart of the c_A predictor.

Read-only w.r.t. the source experiment: geometry and the cached RIMPY references are read from
`SOURCE_EXPERIMENT`; every output goes to `OUTPUT_EXPERIMENT` (a separate directory).

NOTE: only the *source* injection has a random-direction option in sdn_core
(`specular_source_injection_random`). The mic pickup always uses specular target selection;
there is no mic-side random variant.

Usage:
    python3 research/optimise_mic_weight_diagonal.py            # all 112 pairs
    python3 research/optimise_mic_weight_diagonal.py 8          # smoke test on first 8
"""

from __future__ import annotations

import os
import sys
import io
import json
import contextlib
import numpy as np

_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
if _project_root not in sys.path:
    sys.path.append(_project_root)

import geometry
from analysis import analysis as an
from rir_calculators import calculate_sdn_rir_fast, rir_normalisation, enable_basis_disk_cache
from research.optimisation_singleC import optimize_minimize_scalar
from research.validate_c_predictor import _rimpy_cache_paths

# ----------------------------------------------------------------- CONFIG
SOURCE_EXPERIMENT = os.path.join(_project_root, "results", "paper_data",
                                 "aes_fullgrid_7src_3Ddiagonal")          # READ ONLY
OUTPUT_EXPERIMENT = os.path.join(_project_root, "results", "paper_data",
                                 "aes_fullgrid_7src_3Ddiagonal_micweight_specular_cA")  # written here

USE_RANDOM_DIRECTION = False      # False => legacy specular selection (paper default)
C_FROM_RULE = True                # True => c fixed by the c_A rule; False => optimise c
RANDOM_INJECTION_SEED = 42        # only used when USE_RANDOM_DIRECTION
C_RULE = (15.43, -2.44)           # legacy H_src rule (paper Eq. 33): c = 15.43*H_src - 2.44
C_BOUNDS = (1.0, 7.0)
MIC_BOUNDS = (0.0, 6.5)           # matches optimisation_singleC.MIC_BOUNDS
ABSORPTION = 0.2                  # Room A
FS = 44100
ERR_DURATION_MS = 50
# =========================================================================


def build_room(rec):
    w, d, h = rec["room_dims"]
    src = tuple(rec["src_pos"]); mic = tuple(rec["rx_pos"])
    dur = float(rec["duration_s"])
    refl = float(np.sqrt(1.0 - ABSORPTION))
    room = geometry.Room(w, d, h)
    imp = geometry.Source.generate_signal("dirac", int(FS * dur))
    room.set_source(*src, signal=imp["signal"], Fs=FS)
    room.set_microphone(*mic)
    room.wallAttenuation = [refl] * 6
    rp = {"width": w, "depth": d, "height": h, "absorption": ABSORPTION, "reflection": refl,
          "source x": src[0], "source y": src[1], "source z": src[2],
          "mic x": mic[0], "mic y": mic[1], "mic z": mic[2]}
    return room, rp, src, mic, dur


def reference_edc(rec, room, src, mic, dur):
    path, _ = _rimpy_cache_paths(os.path.join(SOURCE_EXPERIMENT, "rimpy_cache"),
                                tuple(rec["room_dims"]), src, mic, dur, FS,
                                reflection_sign=-1, rand_dist=0.1, absorption=ABSORPTION)
    if not os.path.exists(path):
        raise FileNotFoundError(f"cached RIMPY reference missing: {path}")
    ref = rir_normalisation(np.load(path), room, FS, normalize_to_first_impulse=True)["single_rir"]
    return an.compute_edc(ref, FS, plot=False)[0]


def _src_flags(c_val):
    f = {"specular_source_injection": True, "source_weighting": float(c_val)}
    if USE_RANDOM_DIRECTION:
        f["specular_source_injection_random"] = True
        f["random_injection_seed"] = RANDOM_INJECTION_SEED
    return f


def rmse_src_only(rec, room, rp, ref_edc, dur, c_val):
    """RMSE with source weighting c only (m = 1), random injection direction."""
    cfg = {
        "enabled": True, "calculator": "sdn", "label": "SDN",
        "cache_label": f"micrand_src_{rec['run_key']}",
        "use_fast_method": True,
        "flags": _src_flags(c_val),
    }
    _, rir, _, _ = calculate_sdn_rir_fast(rp, "MicRandOpt", room, dur, FS, cfg)
    edc = an.compute_edc(rir_normalisation(rir, room, FS, normalize_to_first_impulse=True)["single_rir"],
                         FS, plot=False)[0]
    return float(an.compute_RMS(edc, ref_edc, range=int(ERR_DURATION_MS), Fs=FS,
                                skip_initial_zeros=True, normalize_by_active_length=True))


def rmse_at(rec, room, rp, ref_edc, dur, c_val, m_val):
    cfg = {
        "enabled": True, "calculator": "sdn", "label": "SDN",
        "cache_label": f"micrand_{rec['run_key']}",
        "use_fast_mic_method": True,
        "flags": {**_src_flags(c_val),
                  "specular_mic_pickup": True, "mic_weighting": float(m_val)},
    }
    _, rir, _, _ = calculate_sdn_rir_fast(rp, "MicRandOpt", room, dur, FS, cfg)
    edc = an.compute_edc(rir_normalisation(rir, room, FS, normalize_to_first_impulse=True)["single_rir"],
                         FS, plot=False)[0]
    return float(an.compute_RMS(edc, ref_edc, range=int(ERR_DURATION_MS), Fs=FS,
                                skip_initial_zeros=True, normalize_by_active_length=True))


def main(max_pairs=None):
    enable_basis_disk_cache()
    os.makedirs(OUTPUT_EXPERIMENT, exist_ok=True)

    with open(os.path.join(SOURCE_EXPERIMENT, "results.json")) as f:
        src_rows = json.load(f)
    if max_pairs:
        src_rows = src_rows[:max_pairs]

    print(f"source experiment : {os.path.basename(SOURCE_EXPERIMENT)} (read-only)")
    print(f"output            : {os.path.basename(OUTPUT_EXPERIMENT)}")
    print(f"pairs             : {len(src_rows)} | random seed {RANDOM_INJECTION_SEED} | "
          f"c from H_src rule c = {C_RULE[0]}*H {C_RULE[1]:+.2f}\n")

    rows = []
    for i, rec in enumerate(src_rows):
        room, rp, src, mic, dur = build_room(rec)
        ref_edc = reference_edc(rec, room, src, mic, dur)
        h = float(rec["h_src_norm"])

        with contextlib.redirect_stdout(io.StringIO()):
            # baseline: no weighting at all
            rmse_base = rmse_src_only(rec, room, rp, ref_edc, dur, 1.0)
            # STAGE 1 - optimise source weighting c (random direction), m = 1
            if C_FROM_RULE:
                c_opt = float(np.clip(C_RULE[0] * h + C_RULE[1], *C_BOUNDS))
                rmse_s1 = rmse_src_only(rec, room, rp, ref_edc, dur, c_opt)
            else:
                res_c = optimize_minimize_scalar(
                    lambda c: rmse_src_only(rec, room, rp, ref_edc, dur, c), C_BOUNDS)
                c_opt, rmse_s1 = float(res_c.x), float(res_c.fun)
            # STAGE 2 - optimise mic weighting m with c fixed at c*
            res_m = optimize_minimize_scalar(
                lambda m: rmse_at(rec, room, rp, ref_edc, dur, c_opt, m), MIC_BOUNDS)
            m_opt, rmse_s2 = float(res_m.x), float(res_m.fun)

        rows.append({
            "run_key": rec["run_key"], "src_idx": rec.get("src_idx"), "rx_idx": rec.get("rx_idx"),
            "room_dims": rec["room_dims"], "src_pos": rec["src_pos"], "rx_pos": rec["rx_pos"],
            "h_src_norm": h, "d_sm_norm": rec.get("d_sm_norm"), "duration_s": dur,
            "optimal_c": c_opt,          # STAGE 1: optimised source weighting (Fig. 8b analogue)
            "optimal_m": m_opt,          # STAGE 2: optimised mic weighting, given c*
            "rmse_baseline": rmse_base,  # c = 1, m = 1
            "rmse_stage1": rmse_s1,      # c*, m = 1
            "rmse_stage2": rmse_s2,      # c*, m*
            "min_rmse": rmse_s1,         # for predict_c_from_proximity (pairs with optimal_c)
            "rmse_c1": rmse_base,        # for predict_c_from_proximity outlier rule
            "random_direction": USE_RANDOM_DIRECTION, "c_from_rule": C_FROM_RULE,
        })
        print(f"  [{i+1}/{len(src_rows)}] {rec['run_key']:>16}  H={h:.3f}  c*={c_opt:.2f}  "
              f"m*={m_opt:.3f}  RMSE {rmse_base:.4f} -> {rmse_s1:.4f} -> {rmse_s2:.4f}", flush=True)

    with open(os.path.join(OUTPUT_EXPERIMENT, "results.json"), "w") as f:
        json.dump(rows, f, indent=2)

    # ---------------------------------------------- Fig. 8b analogue: c* vs H_src
    H  = np.array([r["h_src_norm"] for r in rows])
    C  = np.array([r["optimal_c"] for r in rows])
    M  = np.array([r["optimal_m"] for r in rows])
    e0 = np.array([r["rmse_baseline"] for r in rows])
    e1 = np.array([r["rmse_stage1"] for r in rows])
    e2 = np.array([r["rmse_stage2"] for r in rows])

    def fit(x, y):
        sl, ic = np.polyfit(x, y, 1)
        return sl, ic, 1 - np.sum((y - (sl * x + ic)) ** 2) / np.sum((y - y.mean()) ** 2)

    sc, ic_, r2c = fit(H, C)
    sm, im_, r2m = fit(H, M)

    print(f"\n--- Fig. 8b analogue (random direction) ---")
    print(f"  c* vs H_src : c = {sc:.4f}*H {ic_:+.4f}   R2 = {r2c:.4f}")
    print(f"  m* vs H_src : m = {sm:.4f}*H {im_:+.4f}   R2 = {r2m:.4f}")
    print(f"\n--- mean EDC-RMSE (dB) ---")
    print(f"  baseline (c=1,m=1) : {e0.mean():.4f}")
    print(f"  stage 1  (c*,m=1)  : {e1.mean():.4f}   (gain {e0.mean()-e1.mean():+.4f})")
    print(f"  stage 2  (c*,m*)   : {e2.mean():.4f}   (extra gain {e1.mean()-e2.mean():+.4f})")
    d = e1 - e2
    print(f"  stage-2 effect: improved {np.sum(d>0.01)}, degraded {np.sum(d<-0.01)}, "
          f"unchanged {np.sum(np.abs(d)<=0.01)} of {len(rows)}")
    print(f"  c* range [{C.min():.2f}, {C.max():.2f}] | m* range [{M.min():.2f}, {M.max():.2f}]")

    meta = {
        "description": "Fig. 8b repeated with RANDOM source-injection direction, two-stage: "
                       "stage 1 optimises source weighting c, stage 2 optimises mic weighting m "
                       "with c fixed at c*. Both use the same one-parameter weighting family.",
        "source_experiment": os.path.basename(SOURCE_EXPERIMENT),
        "random_injection_seed": RANDOM_INJECTION_SEED,
        "c_bounds": list(C_BOUNDS), "mic_bounds": list(MIC_BOUNDS),
        "absorption": ABSORPTION, "n_pairs": len(rows),
        "fit_c_vs_h_src": {"slope": float(sc), "intercept": float(ic_), "r2": float(r2c)},
        "fit_m_vs_h_src": {"slope": float(sm), "intercept": float(im_), "r2": float(r2m)},
        "mean_rmse": {"baseline": float(e0.mean()), "stage1": float(e1.mean()),
                      "stage2": float(e2.mean())},
        "note": "'min_rmse'/'rmse_c1' mirror stage1/baseline so predict_c_from_proximity.py "
                "can be pointed here to fit c* vs H_src.",
    }
    with open(os.path.join(OUTPUT_EXPERIMENT, "experiment_config.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"\nWrote results.json + experiment_config.json to {OUTPUT_EXPERIMENT}")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
