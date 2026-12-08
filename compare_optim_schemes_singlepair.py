"""
Overlay the four optimisation schemes on the Room A single-pair EDC/NED figure.

Purpose: decide whether the optimisation schemes are worth showing in the paper
figure, or whether they collapse onto the integer-c family (in which case the
optimisation table already reports them more precisely).

Two families of curves are produced, because they answer different questions:

  GRID  - the coefficients the paper reports in the optimisation table. These
          were optimised over the 16-receiver grid for the centre source, so at
          this one receiver they are *not* optimal; this shows what the paper's
          schemes actually do here.
  PAIR  - re-optimised for this single source-receiver pair. This is the
          achievable ceiling at this receiver, but the values appear nowhere in
          the paper.

The ISM reference and the baseline curves come from the pickle written by
main.py, so the slow rimpy pass is never repeated. Only SDN RIRs are computed,
via the fast superposition method (Sec. VI-A): 2 basis sims for the scalar case
and 7 for the vector case, after which any coefficient is a linear combination.

Run from the project root:  python research/compare_optim_schemes_singlepair.py
"""
import os
import sys
import pickle
from copy import deepcopy

# Locate the project root by a marker file, so this script works whether it sits
# in the project root or in research/, and regardless of the working directory
# the IDE launches it from.
_HERE = os.path.dirname(os.path.abspath(__file__))


def _find_project_root(start):
    d = start
    for _ in range(4):
        if os.path.exists(os.path.join(d, 'experiment_configs.py')):
            return d
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    return start


PROJECT_ROOT = _find_project_root(_HERE)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import numpy as np
import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar, differential_evolution

import geometry
import experiment_configs as exp_config
from analysis import analysis as an
from analysis import plot_room as pp
from analysis.plotting_utils import DISPLAY_NAME_MAP
from rir_calculators import (calculate_sdn_rir_fast, rir_normalisation,
                             enable_basis_disk_cache)

# ============================================================== CONFIGURATION
PICKLE_FILE = "main_sdn_allsws"     # written by main.py, Room A single pair
REFERENCE_KEY = "ISM (rimpy-neg10)"
ERR_MS = 50                          # EDC-RMSE window, matches the paper
BOUNDS = (1.0, 7.0)

# Default: only the optima re-derived for this pair. The paper's tabulated
# coefficients are optimal for the 16-receiver grid, not for this receiver, so
# plotting them here would label a non-optimal curve as an optimum. The
# predictor is left out because this figure precedes the section that defines
# H_src, and because it lands within ~0.1 of the scalar optimum anyway.
SHOW_GRID_SCHEMES = False  # paper's grid-optimised coefficients, applied here
SHOW_PAIR_SCHEMES = True   # re-optimised for this single pair
SHOW_PREDICTOR = False     # the proposed closed-form rule (forward reference)

# Baseline curves kept from the pickle underneath the scheme curves.
# Same reduced set as main.py's PAPER_EXCLUDED.
# Kept: ISM, c=1, c=-2, c=3, c=4, c=7, plus the two per-pair optima = 8 curves.
# c=5 dropped (the scalar optimum 4.71 sits on top of it); c=-2 kept instead of
# c=-3 so the complementary pair on show matches c=4 (pairs are c and 2-c).
BASELINE_EXCLUDED = ['SDN-Test_3', 'SDN-Test5', 'SDN-Test6',
                     'HO-SDN N=2', 'HO-SDN N=3']
# BASELINE_EXCLUDED = ['SDN-Test2', 'SDN-Test3','SDN-Test4','SDN-Test5','SDN-Test6','SDN-Test7',
#                      'SDN-Test_3','SDN-Test_2']

# Room A, centre source, from the paper's optimisation table.
PAPER_C_SRC = 4.78
PAPER_C_GLOBAL = 3.66
PAPER_C_WALL_SRC = [5.57, 4.43, 7.00, 3.16, 1.00, 1.93]
PAPER_C_WALL_GLOB = [1.00, 1.03, 5.80, 1.00, 6.24, 7.00]   # c_wg1

PREDICTOR_SLOPE, PREDICTOR_INTERCEPT = 16.01, -2.72        # alpha_t = 0.2 fit

# ISM is dashed and the integer sweep solid, so give each optimum its own style.
SCHEME_LINESTYLE = {'OPT-csrc-pair': ':', 'OPT-cwsrc-pair': '-.'}

SAVE_FIGURES = True   # written next to main.py's figures, with an _optima suffix
PLOT_REFLECTION_LINES = True   # vertical markers at the ISM reflection arrivals
NED_SHOW_INSET = False  # the c=-2 lag is already visible at full scale
LEGEND_NCOL = 3         # 4 columns overflows the single-column width with 8 curves

# Legend placement/spacing. LEGEND_Y is the legend's top edge in axes fractions
# below the axes, so it must clear the x tick labels and the "Time (s)" label --
# make it more negative if they collide. The other three are in font-size units.
LEGEND_Y = -0.14
LEGEND_COLUMNSPACING = 3.0
LEGEND_HANDLELENGTH = 1.6
LEGEND_HANDLETEXTPAD = 0.5

# Axis limits. None -> fall back to PLOT_CONFIG in analysis/plotting_utils.py.
EDC_XLIM, EDC_YLIM = (0.00, 0.07), None       # e.g. (0.005, 0.06), (-8, 0.2)
NED_XLIM, NED_YLIM = None, None        # e.g. (0, 0.15), (0, 1.2)
# ===========================================================================

np.random.seed(42)
enable_basis_disk_cache()

room_parameters = dict(exp_config.active_room)
Fs = 44100
duration = exp_config.duration

# ------------------------------------------------------------------ ROOM/REF
room_parameters['reflection'] = np.sqrt(1 - room_parameters['absorption'])
room = geometry.Room(room_parameters['width'], room_parameters['depth'],
                     room_parameters['height'])
room.set_microphone(room_parameters['mic x'], room_parameters['mic y'],
                    room_parameters['mic z'])
room.set_source(room_parameters['source x'], room_parameters['source y'],
                room_parameters['source z'], signal="placeholder", Fs=Fs)
room.source.signal = geometry.Source.generate_signal(
    'dirac', int(Fs * duration))['signal']
room.wallAttenuation = [room_parameters['reflection']] * 6

def _resolve_pickle(name):
    """Find the pickle regardless of the launch directory, with or without a
    .pkl suffix (main.py writes it without one)."""
    stem = name[:-4] if name.endswith('.pkl') else name
    tried = []
    for base in (PROJECT_ROOT, _HERE, os.getcwd()):
        for candidate in (stem, stem + '.pkl'):
            path = os.path.join(base, candidate)
            tried.append(path)
            if os.path.exists(path):
                return path
    raise FileNotFoundError(
        f"Could not find pickle '{name}'. Looked in:\n  " + "\n  ".join(tried) +
        "\nRun main.py once with PICKLE_LOAD_RIRS = False to create it.")


pickle_path = _resolve_pickle(PICKLE_FILE)
print(f"Loading RIRs from {pickle_path}")
with open(pickle_path, 'rb') as f:
    rirs = pickle.load(f)

# Same guard as main.py: the pickle must belong to the active room/pair.
_src = np.array([room_parameters['source x'], room_parameters['source y'],
                 room_parameters['source z']], dtype=float)
_mic = np.array([room_parameters['mic x'], room_parameters['mic y'],
                 room_parameters['mic z']], dtype=float)
_expected = int(np.linalg.norm(_src - _mic) / 343.0 * Fs)
_probe = next((k for k in rirs if 'SDN-Test' in k), None)
_nz = np.nonzero(np.abs(np.asarray(rirs[_probe])) > 1e-9)[0]
if abs(int(_nz[0]) - _expected) > 5:
    raise RuntimeError(
        f"Pickle '{PICKLE_FILE}' does not match active room "
        f"'{room_parameters['display_name']}' (direct path {int(_nz[0])} vs "
        f"expected {_expected}). Regenerate it with main.py for this room.")
print(f"Pickle guard OK ({room_parameters['display_name']}, single pair "
      f"src{tuple(_src)} -> mic{tuple(_mic)}).")

edc_ref, _, _ = an.compute_edc(rirs[REFERENCE_KEY], Fs, plot=False)


# ------------------------------------------------------------------ SDN EVAL
def sdn_rir(c, cache_tag="aes_singlepair"):
    """RIR for a scalar c or a 6-element per-wall vector, via the fast method."""
    cfg = {'enabled': True, 'info': 'scheme', 'label': 'SDN-Scheme',
           'flags': {'specular_source_injection': True},
           'use_fast_method': True, 'cache_label': cache_tag}
    if np.ndim(c) == 0:
        cfg['flags']['source_weighting'] = round(float(c), 4)
    else:
        cfg['flags']['node_weighting_vector'] = [float(v) for v in np.squeeze(c)]
    _, rir, _, _ = calculate_sdn_rir_fast(room_parameters, "SDN-Scheme", room,
                                          duration, Fs, deepcopy(cfg))
    return rir_normalisation(rir, room, Fs, True)['single_rir']


def rmse_of(c):
    edc, _, _ = an.compute_edc(sdn_rir(c), Fs, plot=False)
    return an.compute_RMS(edc, edc_ref, range=int(ERR_MS), Fs=Fs,
                          skip_initial_zeros=True, normalize_by_active_length=True)


# ------------------------------------------------------------------- SCHEMES
schemes = []   # (map_key, legend text, coefficient)

if SHOW_PREDICTOR:
    _L = np.array([room_parameters['width'], room_parameters['depth'],
                   room_parameters['height']], dtype=float)
    _d = np.concatenate([_src, _L - _src])
    h_src = (6.0 / np.sum(1.0 / _d)) / np.prod(_L) ** (1.0 / 3.0)
    c_pred = max(PREDICTOR_SLOPE * h_src + PREDICTOR_INTERCEPT, 1.0)
    print(f"\nPredictor: H_src = {h_src:.4f} -> c = {c_pred:.2f}")
    schemes.append(('OPT-pred', f'predicted c={c_pred:.2f}', c_pred))

if SHOW_GRID_SCHEMES:
    schemes += [
        ('OPT-csrc-grid',  f'$c_{{src}}$={PAPER_C_SRC} (grid)',   PAPER_C_SRC),
        ('OPT-cglob',      f'$c_{{global}}$={PAPER_C_GLOBAL}',    PAPER_C_GLOBAL),
        ('OPT-cwsrc-grid', '$c_{wall-src}$ (grid)',               PAPER_C_WALL_SRC),
        ('OPT-cwglob',     '$c_{wall-glob}$',                     PAPER_C_WALL_GLOB),
    ]

optim_log = []   # (description, coefficient, rmse, n_evaluations)

if SHOW_PAIR_SCHEMES:
    print(f"\n--- Re-optimising for this single pair, c in {BOUNDS} "
          f"(per-call solver output follows; summary is reprinted below) ---")

    # 1) scalar: bounded Brent. Needs 2 basis simulations, then every evaluation
    #    is a linear combination of them.
    res = minimize_scalar(rmse_of, bounds=BOUNDS, method='bounded',
                          options={'xatol': 1e-3, 'maxiter': 20})
    c_src_pair = float(res.x)
    optim_log.append(("scalar  (minimize_scalar, bounded Brent, xatol=1e-3)",
                      f"{c_src_pair:.3f}", res.fun, res.nfev))

    # 2) per-wall vector: differential evolution over 6 coefficients. Needs 7
    #    basis simulations; without the fast method this would be ~500 full runs.
    res_v = differential_evolution(
        lambda v: rmse_of(np.asarray(v)), bounds=[BOUNDS] * 6,
        strategy='best1bin', maxiter=8, popsize=12, tol=0.01,
        mutation=(0.5, 1), recombination=0.7, seed=42, polish=True, disp=False)
    c_wall_pair = np.asarray(res_v.x)
    optim_log.append(("per-wall (differential_evolution, popsize=12, seed=42)",
                      str(np.round(c_wall_pair, 2).tolist()), res_v.fun, res_v.nfev))

    # Labelled as optima *over the bounded domain*: values below 1 lie outside it
    # and can score better, so an unqualified "optimum" would read as a
    # contradiction against any negative-c curve in the same figure.
    schemes += [
        ('OPT-csrc-pair',  f'$c^\\star$={c_src_pair:.2f}', c_src_pair),
        ('OPT-cwsrc-pair', '$\\mathbf{c}^\\star$ (per-wall)',       c_wall_pair),
    ]

if optim_log:
    print("\n" + "#" * 78)
    print("#  OPTIMISATION SUMMARY  (two independent runs, this source-receiver pair)")
    print("#" + "-" * 77)
    for desc, coeff, rmse, nfev in optim_log:
        print(f"#  {desc}")
        print(f"#     c*   = {coeff}")
        print(f"#     RMSE = {rmse:.4f} dB   ({nfev} objective evaluations)")
    print(f"#  Optima are over c in {BOUNDS}. Values outside this domain (negative c)")
    print(f"#  can score lower; they are excluded via the NED argument, not the EDC.")
    print("#" * 78)

# --------------------------------------------------------- BUILD + REPORT
print("\n" + "=" * 62)
print(f"{'curve':<34}{'50 ms EDC-RMSE vs ISM':>28}")
print("-" * 62)

for key in [k for k in DISPLAY_NAME_MAP
            if any(k == l.split(':')[0].strip() for l in rirs)
            and k not in BASELINE_EXCLUDED and k != REFERENCE_KEY]:
    label = next(l for l in rirs if l.split(':')[0].strip() == key)
    edc, _, _ = an.compute_edc(rirs[label], Fs, plot=False)
    r = an.compute_RMS(edc, edc_ref, range=int(ERR_MS), Fs=Fs,
                       skip_initial_zeros=True, normalize_by_active_length=True)
    print(f"{DISPLAY_NAME_MAP[key].get('name', key) if isinstance(DISPLAY_NAME_MAP[key], dict) else DISPLAY_NAME_MAP[key]:<34}{r:>26.3f} dB")

print("-" * 62)
for map_key, text, coeff in schemes:
    rirs[f'{map_key}: opt'] = sdn_rir(coeff)
    # Linestyle encodes category: the integer sweep is a family and stays solid,
    # ISM is dashed, and each optimum gets its own style so it is identifiable
    # without the legend and stays distinct in greyscale.
    DISPLAY_NAME_MAP[map_key] = {'name': f'SW-SDN ({text})',
                                 'linestyle': SCHEME_LINESTYLE.get(map_key, ':')}
    edc, _, _ = an.compute_edc(rirs[f'{map_key}: opt'], Fs, plot=False)
    r = an.compute_RMS(edc, edc_ref, range=int(ERR_MS), Fs=Fs,
                       skip_initial_zeros=True, normalize_by_active_length=True)
    print(f"{'SW-SDN (' + text + ')':<34}{r:>26.3f} dB")
print("=" * 62)

# ---------------------------------------------------------------- PLOTTING
# Paths are built from PROJECT_ROOT, not the working directory, so the output
# lands in the same place regardless of where the IDE launches this from. The
# _optima suffix keeps these separate from main.py's figures, which use the
# room name alone and would otherwise be overwritten.
edc_path = ned_path = None
if SAVE_FIGURES:
    fig_dir = os.path.join(PROJECT_ROOT, 'results', 'main_figures')
    os.makedirs(fig_dir, exist_ok=True)
    room_tag = room_parameters['display_name'].lower().replace(' ', '_')
    edc_path = os.path.join(fig_dir, f'edc_{room_tag}_optima.pdf')
    ned_path = os.path.join(fig_dir, f'ned_{room_tag}_optima.pdf')

# Reflection arrival times, computed the same way main.py does.
reflection_times = None
if PLOT_REFLECTION_LINES:
    from analysis import path_tracker as _pt
    from analysis.sdn_path_calculator import (SDNCalculator, ISMCalculator,
                                              PathCalculator)
    tracker = _pt.PathTracker()
    sdn_calc = SDNCalculator(room.walls, room.source.srcPos, room.micPos)
    ism_calc = ISMCalculator(room.walls, room.source.srcPos, room.micPos)
    sdn_calc.set_path_tracker(tracker)
    ism_calc.set_path_tracker(tracker)
    PathCalculator.compare_paths(sdn_calc, ism_calc, max_order=3,
                                 print_comparison=False)
    ism_calc.analyze_paths(max_order=3, print_invalid=False)
    arrivals = tracker.get_latest_arrival_time_by_order('ISM')
    reflection_times = {'first_order': arrivals.get(1),
                        'second_order': arrivals.get(2),
                        'third_order': arrivals.get(3)}
    print(f"Reflection arrivals (s): {reflection_times}")

pp.plot_edc_publication(rirs, Fs, room_name=room_parameters['display_name'],
                        excluded_labels=BASELINE_EXCLUDED,
                        reflection_times=reflection_times,
                        legend_ncol=LEGEND_NCOL, legend_y=LEGEND_Y,
                        legend_columnspacing=LEGEND_COLUMNSPACING,
                        legend_handlelength=LEGEND_HANDLELENGTH,
                        legend_handletextpad=LEGEND_HANDLETEXTPAD,
                        xlim=EDC_XLIM, ylim=EDC_YLIM,
                        output_path=edc_path)
pp.plot_ned_publication(rirs, Fs, room_name=room_parameters['display_name'],
                        show_inset=NED_SHOW_INSET,
                        excluded_labels=BASELINE_EXCLUDED,
                        reflection_times=reflection_times,
                        legend_ncol=LEGEND_NCOL, legend_y=LEGEND_Y,
                        legend_columnspacing=LEGEND_COLUMNSPACING,
                        legend_handlelength=LEGEND_HANDLELENGTH,
                        legend_handletextpad=LEGEND_HANDLETEXTPAD,
                        xlim=NED_XLIM, ylim=NED_YLIM,
                        output_path=ned_path)
plt.show()
