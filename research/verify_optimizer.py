"""
Verify the bounded line search against an exhaustive scan of the objective.

Motivation
----------
In the diagonal experiment, `minimize_scalar` (bounded Brent) returned the upper
bound c=6.999 for 5 of 112 runs, all at the smallest H_src, while the baseline
c=1 scored roughly twice as well. Those runs are rejected by the outlier rule in
predict_c_from_proximity.py. This script checks the premise behind that rule:

  1. Is the EDC-RMSE objective unimodal in c over [1,7]? If it is, Brent is
     reliable and the failures are confined to cases where the minimum sits on
     a bound (no interior bracket to shrink).
  2. Does the optimizer's answer match a dense scan of the same objective?

Every SDN evaluation uses the fast superposition method, so a 121-point scan
costs two basis simulations, not 121 full runs.

Run:  python research/verify_optimizer.py
"""
import os
import sys
import pickle
from copy import deepcopy

_HERE = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = _HERE if os.path.exists(os.path.join(_HERE, 'experiment_configs.py')) \
    else os.path.dirname(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar

import geometry
import experiment_configs as exp_config
from analysis import analysis as an
from rir_calculators import (calculate_sdn_rir_fast, calculate_rimpy_rir,
                             rir_normalisation, enable_basis_disk_cache)

# ============================================================== CONFIGURATION
BOUNDS = (1.0, 7.0)
N_SCAN = 121            # scan resolution over BOUNDS (0.05 steps)
ERR_MS = 50
PICKLE_FILE = "main_sdn_allsws"   # supplies a free ISM reference for the table pair

# Extra source positions. The table pair reuses the pickle's ISM; each extra
# position needs its own rimpy reference (~1-2 min each), so keep this short.
# The wall-adjacent source reproduces the geometry where the failures occurred.
EXTRA_CONFIGS = [
    ("wall-adjacent source", (0.6, 0.6, 2.0), (2.0, 2.0, 1.5)),
    ("off-centre source",    (3.0, 5.0, 2.0), (2.0, 2.0, 1.5)),
]
RUN_EXTRA = True
PLOT = True
# ===========================================================================

np.random.seed(42)
enable_basis_disk_cache()

base_room = dict(exp_config.active_room)
Fs = 44100
duration = exp_config.duration


def build_room(src, mic):
    rp = dict(base_room)
    rp['source x'], rp['source y'], rp['source z'] = src
    rp['mic x'], rp['mic y'], rp['mic z'] = mic
    rp['reflection'] = np.sqrt(1 - rp['absorption'])
    room = geometry.Room(rp['width'], rp['depth'], rp['height'])
    room.set_microphone(*mic)
    room.set_source(*src, signal="placeholder", Fs=Fs)
    room.source.signal = geometry.Source.generate_signal(
        'dirac', int(Fs * duration))['signal']
    room.wallAttenuation = [rp['reflection']] * 6
    return rp, room


def h_src_of(rp):
    L = np.array([rp['width'], rp['depth'], rp['height']], float)
    s = np.array([rp['source x'], rp['source y'], rp['source z']], float)
    d = np.concatenate([s, L - s])
    return (6.0 / np.sum(1.0 / d)) / np.prod(L) ** (1.0 / 3.0)


def make_objective(rp, room, edc_ref, tag):
    def rmse(c):
        cfg = {'enabled': True, 'info': 'scan', 'label': 'SDN-Scan',
               'flags': {'specular_source_injection': True,
                         'source_weighting': round(float(np.squeeze(c)), 4)},
               'use_fast_method': True, 'cache_label': tag}
        _, rir, _, _ = calculate_sdn_rir_fast(rp, "SDN-Scan", room, duration, Fs,
                                              deepcopy(cfg))
        rir = rir_normalisation(rir, room, Fs, True)['single_rir']
        edc, _, _ = an.compute_edc(rir, Fs, plot=False)
        return an.compute_RMS(edc, edc_ref, range=int(ERR_MS), Fs=Fs,
                              skip_initial_zeros=True,
                              normalize_by_active_length=True)
    return rmse


# --------------------------------------------------------------- CONFIGS
cases = []

pickle_path = os.path.join(PROJECT_ROOT, PICKLE_FILE)
if os.path.exists(pickle_path):
    rirs = pickle.load(open(pickle_path, 'rb'))
    rp, room = build_room((base_room['source x'], base_room['source y'],
                           base_room['source z']),
                          (base_room['mic x'], base_room['mic y'],
                           base_room['mic z']))
    edc_ref, _, _ = an.compute_edc(rirs['ISM (rimpy-neg10)'], Fs, plot=False)
    cases.append(("table pair (pickle ISM)", rp, room, edc_ref, "verify_table"))
else:
    print(f"WARNING: {pickle_path} not found; skipping the table pair.")

if RUN_EXTRA:
    for i, (name, src, mic) in enumerate(EXTRA_CONFIGS):
        print(f"Computing rimpy reference for '{name}' ...")
        rp, room = build_room(src, mic)
        rir_ref, _ = calculate_rimpy_rir(rp, duration, Fs, reflection_sign=-1,
                                         tw_fractional_delay_length=0,
                                         randDist=0.1, rand_seed=42)
        rir_ref = rir_normalisation(rir_ref, room, Fs, True)['single_rir']
        edc_ref, _, _ = an.compute_edc(rir_ref, Fs, plot=False)
        cases.append((name, rp, room, edc_ref, f"verify_extra{i}"))

# ----------------------------------------------------------------- VERIFY
grid = np.linspace(BOUNDS[0], BOUNDS[1], N_SCAN)
print("\n" + "=" * 92)
print(f"{'configuration':<26}{'H_src':>7}{'scan c*':>9}{'Brent c*':>10}"
      f"{'|diff|':>8}{'scan RMSE':>11}{'Brent RMSE':>12}{'shape':>15}")
print("-" * 92)

curves = []
for name, rp, room, edc_ref, tag in cases:
    obj = make_objective(rp, room, edc_ref, tag)
    scan = np.array([obj(c) for c in grid])
    c_scan = grid[int(np.argmin(scan))]

    res = minimize_scalar(obj, bounds=BOUNDS, method='bounded',
                          options={'xatol': 1e-3, 'maxiter': 20})

    # interior local minima of the sampled objective
    d = np.diff(scan)
    n_min = int(np.sum((d[:-1] < 0) & (d[1:] > 0)))
    if np.all(d >= 0):
        shape = "monotone up"
    elif np.all(d <= 0):
        shape = "monotone down"
    else:
        shape = f"{n_min} interior min"

    print(f"{name:<26}{h_src_of(rp):>7.3f}{c_scan:>9.2f}{res.x:>10.2f}"
          f"{abs(c_scan - res.x):>8.2f}{scan.min():>11.4f}{res.fun:>12.4f}"
          f"{shape:>15}")
    curves.append((name, scan, c_scan, res.x))

print("=" * 92)
print("A |diff| within the scan step (%.2f) and a unimodal shape mean Brent is\n"
      "reliable here; 'monotone up' marks the boundary case where the minimum\n"
      "sits at c=1 and endpoint convergence is possible." % (grid[1] - grid[0]))

if PLOT and curves:
    fig, ax = plt.subplots(figsize=(9, 6))
    for name, scan, c_scan, c_brent in curves:
        line, = ax.plot(grid, scan, lw=2, label=f"{name}")
        ax.plot(c_scan, scan.min(), 'o', ms=9, mfc='none', mew=2,
                color=line.get_color())
        ax.axvline(c_brent, ls=':', lw=1.2, color=line.get_color())
    ax.set_xlabel(r'Injection coefficient $c$', fontsize=13)
    ax.set_ylabel(f'{ERR_MS} ms EDC-RMSE (dB)', fontsize=13)
    ax.tick_params(labelsize=11)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10)
    ax.set_title('Objective vs $c$: circles = dense-scan minimum, '
                 'dotted = Brent result', fontsize=11)
    fig.tight_layout()
    plt.show()
