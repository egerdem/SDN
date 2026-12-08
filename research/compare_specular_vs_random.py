"""
Specular vs random dominant-direction selection, for one source position.

Runs the per-source c optimisation twice:
  - specular  : i_d = angular-deviation-minimising target (the paper's rule)
  - random    : i_d = random collision-free assignment (derangement), N seeds

`optimisation_singleC.py` is NOT modified; its objective and optimiser are imported.
Random selection is only reachable via the `specular_source_injection_random` flag,
so with this script unused the pipeline behaves exactly as before.

Built-in sanity check: at c = 1 the injection vector is uniform ([1,1,1,1,1]), so the
dominant direction is irrelevant and the baseline RMSE MUST match between the two
modes. A mismatch there means the flag is leaking into something it should not.

Usage:
    python3 research/compare_specular_vs_random.py
"""

from __future__ import annotations

import os
import sys
import io
import json
import contextlib
import numpy as np
from functools import partial

_script_dir = os.path.dirname(os.path.abspath(__file__))
_project_root = os.path.dirname(_script_dir)
if _project_root not in sys.path:
    sys.path.append(_project_root)

import geometry
from rir_calculators import enable_basis_disk_cache
from research.optimisation_singleC import (
    compute_spatial_rmse, optimize_minimize_scalar, BOUNDS,
    REFERENCE_METHOD, DATA_DIR,
)

# ----------------------------------------------------------------- CONFIG
# DATA_FILE = "aes_FULLGRID_center_source.npz"   # simplest case: one source, 16 receivers
# DATA_FILE = "aes_FULLGRID_upper_right_source.npz"   # simplest case: one source, 16 receivers
DATA_FILE = "aes_FULLGRID_top_middle_source.npz"   # simplest case: one source, 16 receivers
# "aes_FULLGRID_top_middle_source.npz",
# "aes_FULLGRID_lower_left_source.npz",

SEEDS = [1, 2, 3, 4, 5]                        # random realisations
ERR_DURATION_MS = 50
SAVE = True
# =========================================================================


def base_cfg(random_seed=None):
    """SW-SDN config; random_seed=None -> specular selection (unchanged default)."""
    flags = {"specular_source_injection": True}
    if random_seed is not None:
        flags["specular_source_injection_random"] = True
        flags["random_injection_seed"] = int(random_seed)
    return {"enabled": True, "info": "c_optimized", "flags": flags}


def run_mode(label, cfg, room, room_parameters, ref_edcs, receiver_positions, duration, Fs):
    """Return (optimal_c, rmse_at_optimum, rmse_at_c1)."""
    obj = partial(compute_spatial_rmse,
                  room=room, room_parameters=room_parameters, sdn_config=cfg,
                  ref_edcs=ref_edcs, receiver_positions=receiver_positions,
                  duration=duration, Fs=Fs, err_duration_ms=ERR_DURATION_MS,
                  source_name=label)
    print(f"  [{label}] optimising...", file=sys.stderr, flush=True)
    with contextlib.redirect_stdout(io.StringIO()):      # silence per-receiver chatter
        rmse_c1 = obj(1.0)
        res = optimize_minimize_scalar(obj, BOUNDS)
    return float(res.x), float(res.fun), float(rmse_c1)


def main():
    enable_basis_disk_cache()

    path = os.path.join(DATA_DIR, DATA_FILE)
    with np.load(path, allow_pickle=True) as data:
        room_parameters = data["room_params"][0]
        source_pos = data["source_pos"]
        receiver_positions = data["receiver_positions"]
        Fs = int(data["Fs"])
        duration = float(data["duration"])
        ref_edcs = dict(np.load(path, allow_pickle=True))[f"edcs_{REFERENCE_METHOD}"]

    room = geometry.Room(room_parameters["width"], room_parameters["depth"], room_parameters["height"])
    impulse = geometry.Source.generate_signal("dirac", int(Fs * duration))
    room.set_source(*source_pos, signal=impulse["signal"], Fs=Fs)
    room_parameters["reflection"] = np.sqrt(1 - room_parameters["absorption"])
    room.wallAttenuation = [room_parameters["reflection"]] * 6

    print(f"File      : {DATA_FILE}")
    print(f"Room      : {room_parameters.get('display_name')} "
          f"({room_parameters['width']}x{room_parameters['depth']}x{room_parameters['height']} m), "
          f"alpha={room_parameters['absorption']}")
    print(f"Source    : ({source_pos[0]:.2f}, {source_pos[1]:.2f}, {source_pos[2]:.2f})  "
          f"| receivers: {len(receiver_positions)} | ref: {REFERENCE_METHOD}\n")

    args = (room, room_parameters, ref_edcs, receiver_positions, duration, Fs)
    spec_c, spec_rmse, spec_c1 = run_mode("specular", base_cfg(None), *args)

    rnd = []
    for s in SEEDS:
        c, r, r1 = run_mode(f"random_s{s}", base_cfg(s), *args)
        rnd.append({"seed": s, "optimal_c": c, "rmse": r, "rmse_c1": r1})

    # ------------------------------------------------------------- report
    print(f"{'mode':>14}{'optimal c':>12}{'RMSE(c*)':>12}{'RMSE(c=1)':>12}")
    print("-" * 50)
    print(f"{'specular':>14}{spec_c:>12.3f}{spec_rmse:>12.4f}{spec_c1:>12.4f}")
    for r in rnd:
        print(f"{('random s=' + str(r['seed'])):>14}{r['optimal_c']:>12.3f}"
              f"{r['rmse']:>12.4f}{r['rmse_c1']:>12.4f}")
    cs = np.array([r["optimal_c"] for r in rnd]); rs = np.array([r["rmse"] for r in rnd])
    print("-" * 50)
    print(f"{'random mean':>14}{cs.mean():>12.3f}{rs.mean():>12.4f}")
    print(f"{'random std':>14}{cs.std():>12.3f}{rs.std():>12.4f}")
    print(f"\nrandom - specular (RMSE at optimum): {rs.mean() - spec_rmse:+.4f} dB")

    c1s = np.array([r["rmse_c1"] for r in rnd])
    ok = np.allclose(c1s, spec_c1, atol=1e-9)
    print(f"sanity: RMSE(c=1) identical across modes -> {ok}  "
          f"(uniform injection at c=1, so i_d must not matter)")
    if not ok:
        print(f"  !! specular={spec_c1:.6f} random={c1s}")

    if SAVE:
        out = os.path.join(DATA_DIR, "specular_vs_random_comparison.json")
        with open(out, "w") as f:
            json.dump({"file": DATA_FILE, "reference": REFERENCE_METHOD,
                       "specular": {"optimal_c": spec_c, "rmse": spec_rmse, "rmse_c1": spec_c1},
                       "random": rnd,
                       "random_mean_c": float(cs.mean()), "random_std_c": float(cs.std()),
                       "random_mean_rmse": float(rs.mean()), "random_std_rmse": float(rs.std()),
                       "baseline_c1_consistent": bool(ok)}, f, indent=2)
        print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
