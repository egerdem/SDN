import os
import numpy as np
import geometry
import matplotlib.pyplot as plt
import pickle

from analysis import plot_room as pp
from analysis import path_tracker
from analysis.sdn_path_calculator import SDNCalculator, ISMCalculator, PathCalculator
from analysis import frequency as ff
from analysis import EchoDensity as ned
from analysis import analysis as an

from rir_calculators import calculate_pra_rir, calculate_rimpy_rir, calculate_sdn_rir, calculate_sdn_rir_fast
from rir_calculators import calculate_ho_sdn_rir, rir_normalisation

import experiment_configs as exp_config
import argparse
import sys
import matplotlib

# =============================================================================
# PAPER FIGURE PRESETS
# -----------------------------------------------------------------------------
# Each preset is a set of overrides applied to the flags defined below, after
# they are read from this file. Running main.py with no arguments changes
# nothing, so interactive use from an IDE behaves exactly as before.
#
#   python main.py --list-figures
#   python main.py --figure icassp-edc-ned --save --no-show
#
# To add a figure, add an entry here naming only the flags it needs to change.
# =============================================================================
FIGURE_PRESETS = {
    'icassp-edc-ned': dict(
        room='aes',
        # axis limits: None anywhere falls back to PLOT_CONFIG
        EDC_XLIM=(0.005, 0.06), NED_XLIM=(0, 0.15),
        PICKLE_LOAD_RIRS=True,
        file_name="main_sdn_allsws",
        PAPER_EXCLUDED=['SDN-Test2', 'SDN-Test4', 'SDN-Test6', 'SDN-Test_2'],
        PLOT_EDC=True, PLOT_NED=True, UNIFIED_PLOTS=False,
    ),
    'taslp-edc-ned': dict(
        room='aes',
        EDC_XLIM=(0.005, 0.07), NED_XLIM=(0, 0.15),
        PICKLE_LOAD_RIRS=True,
        file_name="main_sdn_allsws",
        only_methods=['SDN-Test_2', 'SDN-Test1', 'SDN-Test2', 'SDN-Test3', 'SDN-Test4','SDN-Test7', 'SDN-c_center', 'SDN-fast2'],
        # PAPER_EXCLUDED=['SDN-Test_3', 'SDN-Test5','SDN-Test6', 'HO-SDN N=2','HO-SDN N=3'],
        PLOT_EDC=True, PLOT_NED=True, UNIFIED_PLOTS=False,
    ),

    'taslp-edc-only': dict(
        room='aes',
    EDC_XLIM=(0.005, 0.08),
        PICKLE_LOAD_RIRS=True,
        file_name="main_sdn_allsws",
        PAPER_EXCLUDED=['SDN-Test_3','SDN-Test_2', 'SDN-Test2', 'SDN-Test3', 'SDN-Test4', 'SDN-Test5','SDN-Test6','SDN-Test7'],
        PLOT_EDC=True, PLOT_NED=False, UNIFIED_PLOTS=False,
        interactive_rirs=True,
    ),

    # Lossless RIR figure (rir_noabs_v1.pdf). Short duration: only the direct
    # sound and the first two reflection orders are shown.
    'rir-noabs': dict(
        room='aes',
        duration=0.2,
        PICKLE_LOAD_RIRS=False,
        # Only the lossless SDN run; every other method is disabled.
        only_methods=['SDN-Original (c=1), no loss'],
        PLOT_EDC=False, PLOT_NED=False, UNIFIED_PLOTS=False,
        interactive_rirs=True,
    ),

    'interactive': dict(
        UNIFIED_PLOTS=True, PLOT_EDC=False, PLOT_NED=False,
    ),
}

_ROOMS = {'aes': exp_config.room_aes,
          'journal': exp_config.room_journal,
          'waspaa': exp_config.room_waspaa}
_DURATIONS = {'AES Room': 1, 'Journal Room': 1.2, 'WASPAA Room': 1.8, 'Cube6 Room': 1}

_p = argparse.ArgumentParser(description="SDN paper figure generation.")
_p.add_argument('--figure', choices=sorted(FIGURE_PRESETS),
                help="apply a named paper-figure preset")
_p.add_argument('--list-figures', action='store_true',
                help="list available presets and exit")
_p.add_argument('--room', choices=sorted(_ROOMS), help="override the room")
_p.add_argument('--save', dest='save', action='store_true', default=None,
                help="save EDC/NED figures as PDF")
_p.add_argument('--no-save', dest='save', action='store_false',
                help="do not save figures")
_p.add_argument('--no-show', action='store_true',
                help="headless: use the Agg backend and skip interactive windows")
# parse_known_args so stray IDE/pytest arguments never break the script
_args, _ = _p.parse_known_args()

if _args.list_figures:
    print("Available figure presets:\n")
    for _name, _cfg in sorted(FIGURE_PRESETS.items()):
        print(f"  {_name}")
        for _k, _v in _cfg.items():
            print(f"      {_k} = {_v!r}")
    print("\nUsage: python main.py --figure <name> [--save] [--no-show] [--room aes]")
    sys.exit(0)

matplotlib.use('Agg' if _args.no_show else 'Qt5Agg')
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype']  = 42

# --- Method Configurations ---
# Import from experiment_configs
ism_methods = exp_config.ism_methods
sdn_tests = exp_config.sdn_tests
ho_sdn_tests = exp_config.ho_sdn_tests

""" Method flags """
PLOT_SDN_BASE = False
RUN_SDN_Test1b = False
RUN_SDN_Test1c = False
PLOT_TREBLE = False

PICKLE_LOAD_RIRS = False  # Load RIRs from pickle file
# file_name = "rirs_c_cSN_cSPMAT_rimneg_ho3ho2.pkl"
# file_name = "rirs_c_cSN_cSPMAT_rimneg_ho3ho2.pkl"
# file_name = "rirs_c_cSN.pkl"
# file_name = "pra_n2swc3_n2swc5_n3_swc3_hoN2_hoN3_c5_c1.pkl"  #
file_name = "main_sdn_allsws"

""" Visualization flags """
PLOT_ROOM = False  # 3D Room Visualisation
PLOT_ISM_PATHS = False  # Visualize example ISM paths
ISM_SDN_PATH_DIFF_TABLE = False  # Run path analysis (ISM vs SDN comparison, invalid paths, visualization)
PLOT_REFLECTION_LINES = True  # Plot vertical lines at reflection arrival times
SAVE_audio = False
SAVE_FIGURES = False   # Save EDC and NED figures as PDF

# Curves omitted from the paper EDC/NED figures, given as DISPLAY_NAME_MAP keys.
# Set to [] to plot every method present in `rirs`.
# Kept set: ISM, c=1, c=3, c=4, c=5, c=7, c=-3, HO-SDN (N=3) -- c=3/4/5/7 give the
# monotone family, c=-3 the complementary pair for the EDC/NED contrast.
# PAPER_EXCLUDED = ['SDN-Test2', 'SDN-Test6', 'SDN-Test_2', 'HO-SDN N=2'] # for TASLP Figure
PAPER_EXCLUDED = ['SDN-Test2','SDN-Test4','SDN-Test6','SDN-Test_2'] # for ICASSP figure, with PICKLE_LOAD_RIRS=True, file_name = "main_sdn_allsws"


# Add one SW-SDN curve at the coefficient the geometric predictor gives for the
# active source position (c_univ = max(slope*H_src + intercept, 1)); costs a single
# SDN run, so it works with PICKLE_LOAD_RIRS = True. To avoid a curve that merely
# overlaps c=5, consider adding 'SDN-Test5' to PAPER_EXCLUDED when this is on.
ADD_PREDICTED_C = True
PREDICTOR_SLOPE, PREDICTOR_INTERCEPT = 16.01, -2.72   # alpha_t = 0.2 fit (paper Eq.)

""" Analysis flags """
PLOT_EDC = True
PLOT_NED = False   # Plot Normalized Echo Density

# Axis limits for the paper EDC/NED figures. None -> use PLOT_CONFIG defaults
# from analysis/plotting_utils.py. Presets may override these.
EDC_XLIM = None          # e.g. (0.005, 0.06)
EDC_YLIM = None          # e.g. (-8, 0.2)
EDC_INSET_XLIM = None
EDC_INSET_YLIM = None
NED_XLIM = None          # e.g. (0, 0.15)
NED_YLIM = None          # e.g. (0, 1.2)
NED_INSET_XLIM = None
NED_INSET_YLIM = None
NED_SHOW_INSET = False  # Show zoomed inset panel on NED plot
PLOT_lsd = False  # Plot LSD
PLOT_FREQ = False  # Frequency response plot
UNIFIED_PLOTS = True  # Flag to switch between unified and separated plots
normalize_to_first_impulse = True  # Set this to True if you want to normalize to first impulse

Print_RIR_comparison_metrics = False
interactive_rirs = True  # Set to True to enable interactive RIR comparison
pulse_analysis = "upto_4"
plot_smoothed_rirs = False

# =============================================================================
# APPLY CLI OVERRIDES
# The preset is applied first, then any explicit flag, so
#   --figure icassp-edc-ned --no-save
# runs the preset but skips saving. With no arguments nothing below changes.
# =============================================================================
_selected_room = None
_selected_duration = None
_only_methods = None
if _args.figure:
    for _key, _value in FIGURE_PRESETS[_args.figure].items():
        if _key == 'room':
            _selected_room = _value
        elif _key == 'duration':
            _selected_duration = _value
        elif _key == 'only_methods':
            _only_methods = list(_value)
        elif _key not in globals():
            raise KeyError(f"preset '{_args.figure}' sets unknown flag '{_key}'")
        else:
            globals()[_key] = _value
    SAVE_FIGURES = True          # presets exist to produce files
    print(f"[preset] {_args.figure}")

if _only_methods is not None:
    # The method dicts are built at import time with 'enabled' already baked in,
    # so the CLI flips them here rather than setting the module-level flags.
    _all = {}
    for _d in (ism_methods, sdn_tests, ho_sdn_tests):
        for _name, _cfg in _d.items():
            _cfg['enabled'] = False
            _all[_name] = _cfg
    for _name in _only_methods:
        if _name not in _all:
            raise KeyError(f"unknown method '{_name}'. Available: {sorted(_all)}")
        _all[_name]['enabled'] = True
    print(f"[preset] methods enabled: {_only_methods}")

if _args.room:
    _selected_room = _args.room
if _args.save is not None:
    SAVE_FIGURES = _args.save
if _selected_room:
    exp_config.active_room = _ROOMS[_selected_room]
    exp_config.duration = _DURATIONS[exp_config.active_room['display_name']]

# --- Room Setup ---
# Use active room from experiment_configs
room_parameters = exp_config.active_room

# Parameters
duration = exp_config.duration  # room-specific duration from experiment_configs
duration_in_ms = 1000 * duration  # Convert to milliseconds

duration= 1
if _selected_duration is not None:
    duration = _selected_duration
    duration_in_ms = 1000 * duration

Fs = 44100
num_samples = int(Fs * duration)
rirs = {}
default_rirs = set()  # Track which RIRs should be black
rirs_analysis = {}
# Assign source signals
impulse_dirac = geometry.Source.generate_signal('dirac', num_samples)
impulse_gaussian = geometry.Source.generate_signal('gaussian', num_samples)

# print room name and duration of the experiment
print(f"\n=== {room_parameters['display_name']} ===")
print(f"Duration: {duration} seconds")

room = geometry.Room(room_parameters['width'], room_parameters['depth'], room_parameters['height'])
room.set_microphone(room_parameters['mic x'], room_parameters['mic y'], room_parameters['mic z'])
room.set_source(room_parameters['source x'], room_parameters['source y'], room_parameters['source z'],
                signal="will be replaced", Fs=Fs)

room_dim = np.array([room_parameters['width'], room_parameters['depth'], room_parameters['height']])

# Setup signal
room.source.signal = impulse_dirac['signal']
# room.source.signal = impulse_gaussian['signal']

# Calculate reflection coefficient - will be overwritten for each method
room_parameters['reflection'] = np.sqrt(1 - room_parameters['absorption'])
room.wallAttenuation = [room_parameters['reflection']] * 6


# Function to run SDN tests with given configuration, new implementation (SDN-Ege)
def run_sdn_test(test_name, config):
    # Store original signal
    original_signal = room.source.signal

    # Check if a specific source signal is requested
    if 'source_signal' in config:
        if config['source_signal'] == 'gaussian':
            room.source.signal = impulse_gaussian['signal']
            print(f"Using Gaussian impulse for {test_name}")
        elif config['source_signal'] == 'dirac':
            room.source.signal = impulse_dirac['signal']
            print(f"Using Dirac impulse for {test_name}")

    # Check for either source-side or mic-side fast method
    if config.get('use_fast_method', False) or config.get('use_fast_mic_method', False):
        fast_type = "SOURCE-SIDE" if config.get('use_fast_method', False) else "MIC-SIDE"
        print(f"--- Running {test_name} with {fast_type} FAST method (Analytic Reconstruction) ---")
        sdn, rir, label, is_default = calculate_sdn_rir_fast(room_parameters, test_name, room, duration, Fs, config)
    else:
        sdn, rir, label, is_default = calculate_sdn_rir(room_parameters, test_name, room, duration, Fs, config)

    if 'source_signal' in config:
        room.source.signal = original_signal

    rirs[label] = rir

    # Track if this is a default configuration
    if is_default:
        default_rirs.add(label)

    return sdn


# Function to run HO-SDN tests with given configuration
def run_ho_sdn_test(test_name, config):
    # Store original signal
    original_signal = room.source.signal

    # Check if a specific source signal is requested
    if 'source_signal' in config:
        if config['source_signal'] == 'gaussian':
            room.source.signal = impulse_gaussian['signal']
            print(f"Using Gaussian impulse for {test_name}")
        elif config['source_signal'] == 'dirac':
            room.source.signal = impulse_dirac['signal']
            print(f"Using Dirac impulse for {test_name}")

    # Get order from config
    order = config.get('order')  # Default to order 2 if not specified

    # Calculate HO-SDN RIR
    rir, label = calculate_ho_sdn_rir(room_parameters, Fs, duration, config['source_signal'], order=order)

    # Restore original signal
    if 'source_signal' in config:
        room.source.signal = original_signal

    # Add info to label if provided
    if 'info' in config and config['info']:
        label = f"{label}: {config['info']}"

    rirs[label] = rir

    return rir, label


def get_method_pairs():
    """Get pairs of methods with their original labels and configurations.
    Returns a list of dictionaries with clean method names and their configurations."""
    pairs = []

    # Get actual labels from rirs dictionary
    method_labels = list(rirs.keys())

    # Generate pairs with configurations
    for i in range(len(method_labels)):
        for j in range(i + 1, len(method_labels)):
            label1 = method_labels[i]
            label2 = method_labels[j]

            # Get base labels (before the colon)
            base1 = label1.split(': ')[0] if ': ' in label1 else label1
            base2 = label2.split(': ')[0] if ': ' in label2 else label2

            # Extract configuration info if available (after the colon)
            info1 = label1.split(': ')[1] if ': ' in label1 else ''
            info2 = label2.split(': ')[1] if ': ' in label2 else ''

            # Get binary flags from the label // new part
            flags1 = {}
            flags2 = {}

            # Extract flags from the label
            if 'Test' in base1:
                test_name = base1.split('Test')[1].split()[0]  # Get test number
                if test_name in sdn_tests:
                    flags1 = sdn_tests[test_name]['flags']

            if 'Test' in base2:
                test_name = base2.split('Test')[1].split()[0]  # Get test number
                if test_name in sdn_tests:
                    flags2 = sdn_tests[test_name]['flags']

            # Combine configurations and flags
            combined_info = ""
            if info1 and info2:
                combined_info = f"{info1} vs {info2}"
            elif info1:
                combined_info = info1
            elif info2:
                combined_info = info2

            # Add flag differences to combined_info // new part
            flag_diffs = []
            all_flags = set(flags1.keys()) | set(flags2.keys())
            for flag in all_flags:
                if flag not in flags1 or flag not in flags2 or flags1[flag] != flags2[flag]:
                    flag_diffs.append(f"{flag}={flags1.get(flag, 'False')} vs {flags2.get(flag, 'False')}")

            if flag_diffs:
                if combined_info:
                    combined_info += " | "
                combined_info += " | ".join(flag_diffs)

            pairs.append({
                'pair': f"{base1} vs {base2}",
                'label1': label1,
                'label2': label2,
                'info': combined_info
            })

    return pairs


if __name__ == '__main__':
    if not PICKLE_LOAD_RIRS:
        # Loop through ISM/rimPy methods
        for method_name, config in ism_methods.items():
            if config['enabled']:
                print(f"--- Running {method_name}: {config.get('info', '')} ---")
                # Call the respective function with its parameters
                rir, label = config['function'](
                    room_parameters,
                    duration,
                    Fs,
                    **config['params']
                )
                rirs[label] = rir

        if duration > 0.7:
            # Theoretical RT60 if room dimensions and absorption are provided
            if room_dim is not None and room_parameters['absorption'] is not None:
                rt60_sabine, rt60_eyring = pp.calculate_rt60_theoretical(room_dim, room_parameters['absorption'])
                print(f"\nTheoretical RT60 values of the room with a= {room_parameters['absorption']}:")
                print(f"Sabine: {rt60_sabine:.3f} s")
                print(f"Eyring: {rt60_eyring:.3f} s")

        # Calculate SDN-Base RIR
        if PLOT_SDN_BASE:
            from archive.sdn_base import calculate_sdn_base_rir

            sdn_base_rir = calculate_sdn_base_rir(room_parameters, duration, Fs)
            label = 'SDN-Base (original)'
            rirs[label] = sdn_base_rir

        # Run SDN tests
        for test_name, config in sdn_tests.items():
            if config['enabled']:
                sdn = run_sdn_test(test_name, config)

        # Run HO-SDN tests
        for test_name, config in ho_sdn_tests.items():
            if config['enabled']:
                rir, label = run_ho_sdn_test(test_name, config)

        # Normalize all RIRs

        rirs = rir_normalisation(rirs, room, Fs, normalize_to_first_impulse)

    else:  # rirs are loaded from pickle:
        with open(file_name, 'rb') as f:
            rirs = pickle.load(f)

        # The pickle holds RIRs for whatever room/pair was active when it was written.
        # Plotting them under a different active_room would silently produce a figure
        # whose curves, room label and reflection lines disagree, so verify that the
        # direct-path arrival matches the current source-microphone distance.
        _src = np.array([room_parameters['source x'], room_parameters['source y'],
                         room_parameters['source z']], dtype=float)
        _mic = np.array([room_parameters['mic x'], room_parameters['mic y'],
                         room_parameters['mic z']], dtype=float)
        _expected = int(np.linalg.norm(_src - _mic) / 343.0 * Fs)
        # Probe an SDN RIR: ISM references jitter their image positions.
        _probe = next((k for k in rirs if 'SDN-Test' in k), None)
        if _probe is None:
            print(f"WARNING: pickle '{file_name}' has no SDN-Test RIR to probe; "
                  f"cannot verify it matches '{room_parameters['display_name']}'.")
        else:
            _nz = np.nonzero(np.abs(np.asarray(rirs[_probe])) > 1e-9)[0]
            _actual = int(_nz[0]) if len(_nz) else -1
            if abs(_actual - _expected) > 5:
                raise RuntimeError(
                    f"Pickle '{file_name}' does not match the active room "
                    f"'{room_parameters['display_name']}'.\n"
                    f"  direct path in '{_probe}': sample {_actual}\n"
                    f"  expected for src{tuple(_src)} -> mic{tuple(_mic)}: sample {_expected}\n"
                    f"Set PICKLE_LOAD_RIRS = False to recompute for this room, or "
                    f"point file_name at the pickle belonging to it.")
            print(f"Pickle guard OK: direct path at sample {_actual} "
                  f"(expected {_expected}) for '{room_parameters['display_name']}'.")

    # Add the curve for the injection coefficient the geometric predictor returns
    # for this source position, so the figure shows where the proposed rule falls
    # within the swept family. One SDN run; the ISM reference is reused untouched.
    if ADD_PREDICTED_C:
        _L = np.array([room_parameters['width'], room_parameters['depth'],
                       room_parameters['height']], dtype=float)
        _s = np.array([room_parameters['source x'], room_parameters['source y'],
                       room_parameters['source z']], dtype=float)
        _d = np.concatenate([_s, _L - _s])  # perpendicular distances to the six walls
        _h_src = (6.0 / np.sum(1.0 / _d)) / np.prod(_L) ** (1.0 / 3.0)
        _c_pred = max(PREDICTOR_SLOPE * _h_src + PREDICTOR_INTERCEPT, 1.0)
        print(f"Predictor: H_src = {_h_src:.4f} -> c = {_c_pred:.2f}")

        _cfg = {'enabled': True, 'info': f'c{_c_pred:.2f}', 'label': 'SDN-Pred',
                'flags': {'specular_source_injection': True,
                          'source_weighting': round(_c_pred, 4)}}
        _, _rir_pred, _, _ = calculate_sdn_rir(room_parameters, 'SDN-Pred', room,
                                               duration, Fs, _cfg)
        rirs[f'SDN-Pred: c{_c_pred:.2f}'] = rir_normalisation(
            _rir_pred, room, Fs, normalize_to_first_impulse)['single_rir']

        # The legend text is taken from DISPLAY_NAME_MAP, so register the curve
        # there with its computed value (appending puts it last in the legend).
        from analysis.plotting_utils import DISPLAY_NAME_MAP as _DNM
        _DNM['SDN-Pred'] = {'name': f'SW-SDN (predicted c={_c_pred:.2f})'}

    # Calculate reflection arrival times if needed
    reflection_times = None
    if PLOT_REFLECTION_LINES:
        path_tracker = path_tracker.PathTracker()
        sdn_calc = SDNCalculator(room.walls, room.source.srcPos, room.micPos)
        ism_calc = ISMCalculator(room.walls, room.source.srcPos, room.micPos)
        sdn_calc.set_path_tracker(path_tracker)
        ism_calc.set_path_tracker(path_tracker)

        # Compare paths and analyze invalid ISM paths (without printing)
        PathCalculator.compare_paths(sdn_calc, ism_calc, max_order=3, print_comparison=False)
        ism_calc.analyze_paths(max_order=3, print_invalid=False)

        # Get arrival times for each order
        arrival_times = path_tracker.get_latest_arrival_time_by_order('ISM')
        reflection_times = {
            'first_order': arrival_times.get(1),
            'second_order': arrival_times.get(2),
            'third_order': arrival_times.get(3)
        }

        if pulse_analysis == "upto_4":
            # Get the arrival time for 3rd order reflections
            arrival_time_3rd = arrival_times.get(4)  # in seconds
            if arrival_time_3rd is not None:
                sample_idx_3rd = int(arrival_time_3rd * Fs)  # convert to samples

                # Count nonzero samples for SDN and ISM up to 3rd order arrival
                threshold = 0  # threshold for considering a sample nonzero

                # For SDN original
                sdn_rir = rirs.get('SDN-Original:  ')
                if sdn_rir is not None:
                    sdn_nonzero = np.sum(np.abs(sdn_rir[:sample_idx_3rd]) > threshold)
                    print(f"\nSDN nonzero samples up to 4rd order ({arrival_time_3rd:.3f}s): {sdn_nonzero}")

                # For ISM rimPy negative

                ism_rir = rirs.get('ISM-rimpy-negREF')
                if ism_rir is not None:
                    ism_nonzero = np.sum(np.abs(ism_rir[:sample_idx_3rd]) > threshold)
                    print(f"ISM-rimpy-neg nonzero samples up to 4rd order ({arrival_time_3rd:.3f}s): {ism_nonzero}")

                # Print valid ISM paths count
                path_tracker.print_valid_paths_count(4)

    if interactive_rirs:
        reversed_rirs = dict(reversed(list(rirs.items())))
        if UNIFIED_PLOTS:
            pp.create_unified_interactive_plot(reversed_rirs, Fs, room_parameters,
                                               reflection_times=reflection_times)
            plt.show(block=False)
        else:
            import importlib
            # from analysis import plot_room as pp

            # importlib.reload(pp)
            # reversed_rirs: last-configured curve is drawn first (bottom layer)
            pp.create_interactive_rir_plot(reversed_rirs, Fs, put_rect=True)
            plt.show(block=False)

    # Calculate RT60 values for all RIRs
    if duration > 0.7:

        rt60_values = {}
        for label, rir in rirs.items():
            # rt60_values[label] = pp.calculate_rt60_from_rir(rir, Fs, plot=False)
            rt60_values[label] = an.calculate_rt60_from_rir(rir, Fs, plot=False)

        print("\nReverberation Time Analysis:")
        print("-" * 50)
        print("\nMeasured RT60 values:")
        for label, rt60 in rt60_values.items():
            print(f"{label}: {rt60:.3f} s")

    _fig_dir = os.path.join(os.path.dirname(__file__), 'results', 'main_figures')
    os.makedirs(_fig_dir, exist_ok=True)
    _room_tag = room_parameters['display_name'].lower().replace(' ', '_')

    if PLOT_EDC:
        if not UNIFIED_PLOTS:
            _edc_path = os.path.join(_fig_dir, f'edc_{_room_tag}.pdf') if SAVE_FIGURES else None
            pp.plot_edc_publication(rirs, Fs, room_name=room_parameters['display_name'],
                                    xlim=EDC_XLIM, ylim=EDC_YLIM,
                                    inset_xlim_override=EDC_INSET_XLIM,
                                    inset_ylim_override=EDC_INSET_YLIM,
                                    excluded_labels=PAPER_EXCLUDED,
                                    reflection_times=reflection_times,
                                    output_path=_edc_path)

    if PLOT_NED and not UNIFIED_PLOTS:
        _ned_path = os.path.join(_fig_dir, f'ned_{_room_tag}.pdf') if SAVE_FIGURES else None
        pp.plot_ned_publication(rirs, Fs, room_name=room_parameters['display_name'],
                                show_inset=NED_SHOW_INSET,
                                xlim=NED_XLIM, ylim=NED_YLIM,
                                inset_xlim_override=NED_INSET_XLIM,
                                inset_ylim_override=NED_INSET_YLIM,
                                excluded_labels=PAPER_EXCLUDED,
                                reflection_times=reflection_times,
                                output_path=_ned_path)

    if PLOT_lsd:
        # Get all unique pairs of RIR labels
        rir_labels = list(rirs.keys())
        i = 0
        for j in range(i + 1, len(rir_labels)):
            label1 = rir_labels[i]
            label2 = rir_labels[j]
            rir1 = rirs[label1]
            rir2 = rirs[label2]
            lsd_values = an.compute_LSD(rir1, rir2, Fs)
            print(f"{label1} vs {label2}: {lsd_values:.2f} dB LSD difference")
            an.plot_spectral_comparison(rir1, rir2, Fs=Fs, label1=label1, label2=label2)

    if PLOT_FREQ:
        # Calculate and plot frequency responses for all RIRs
        for rir_label, rir in rirs.items():
            # Add RT60 to the label
            plot_label = f"{rir_label} (RT60: {rt60_values[rir_label]:.3f}s)"
            freq, magnitude = ff.calculate_frequency_response(rir, Fs)
            ff.plot_frequency_response(freq, magnitude, label=f'FRF {plot_label}')

    # Process method pairs once
    method_pairs = get_method_pairs()

    if Print_RIR_comparison_metrics:
        # Compute all RIR metrics in batch (moved to analysis.py)
        rirs_analysis = an.compute_rir_metrics_batch(rirs, Fs)

        # Print individual RIR metrics
        an.print_rir_metrics(rirs_analysis)

        # Store comparison results for both energy and smoothed signals
        comparison_results = {
            'early_energy': [],
            'smoothed_energy': []
        }

        # Compare energy signals between all pairs
        energy_comparisons = an.compare_rir_pairs(rirs_analysis, method_pairs, comparison_type='early_energy')
        comparison_results['early_energy'] = energy_comparisons
        an.print_comparison_results(energy_comparisons, "Energy (squared RIRs) Signal Comparison Results")

        # Compare smoothed signals between all pairs
        smoothed_comparisons = an.compare_rir_pairs(rirs_analysis, method_pairs, comparison_type='smoothed_energy')
        comparison_results['smoothed_energy'] = smoothed_comparisons
        an.print_comparison_results(smoothed_comparisons,
                                    "Smoothed (hann windowed squared RIRs) Signal Comparison Results")

        print("\n")

        # Compare EDCs between all pairs
        edc_comparisons = an.compare_edc_pairs(rirs, get_method_pairs(), Fs)
        an.print_edc_comparisons(edc_comparisons)

    if plot_smoothed_rirs:
        # Iterate through each method in rirs_analysis
        for rir_label, signals in rirs_analysis.items():
            plt.figure(figsize=(12, 6))

            # Plot Energy Signal
            plt.plot(signals["energy"], label=f'Energy Signal - {rir_label}', color='blue')

            # Plot Smoothed Signal
            plt.plot(signals["smoothed_energy"], label=f'Smoothed Energy Signal - {rir_label}', color='orange')

            # Add titles and labels
            plt.title(f'Energy and Smoothed Energy Signals for {rir_label}')
            plt.xlabel('Sample Index')
            plt.ylabel('Amplitude')
            plt.grid()
            plt.legend()

            # Show the plot
            plt.show()

# Only Path Length Analysis, No RIR Calculation
if ISM_SDN_PATH_DIFF_TABLE:

    if not PLOT_REFLECTION_LINES:
        path_tracker = path_tracker.PathTracker()
        sdn_calc = SDNCalculator(room.walls, room.source.srcPos, room.micPos)
        ism_calc = ISMCalculator(room.walls, room.source.srcPos, room.micPos)
        sdn_calc.set_path_tracker(path_tracker)
        ism_calc.set_path_tracker(path_tracker)

    PathCalculator.compare_paths(sdn_calc, ism_calc, max_order=3, print_comparison=True)
    # analyze_paths() returns a list of invalid paths (only for ISM calculator)
    invalid_paths = ism_calc.analyze_paths(max_order=3, print_invalid=True)

    # Visualize example ISM paths
    example_paths = [
        # ['s', 'east', 'west', 'm'],
        # ['s', 'west', 'm'],
        # ['s', 'ceiling', 'm'],
        # ['s', 'm'],
        # ['s', 'west', 'east', 'north', 'm']
    ]

    for path in example_paths:
        pp.plot_ism_path(room, ism_calc, path)
        plt.show()

if PLOT_ROOM:
    if not ISM_SDN_PATH_DIFF_TABLE:
        pp.plot_room(room)

if pulse_analysis == "all":
    # Pulse analysis moved to analysis.py for better organization
    pulse_results = an.analyze_rir_pulses(rirs, Fs, print_results=True)

import pickle
# # # Save the RIRs to a file
#
try:
    with open(file_name, 'rb') as f:
        existing_rirs = pickle.load(f)

    print("filename: ", file_name)
    # If the file exists, write a message
    print("File already exists. Not overwriting. Please delete the file to save new data.")
#
# # dump the file otherwise
except FileNotFoundError:
    # If the file doesn't exist, write the new data
    print("File not found. Saving new data.")
    # Save the RIRs to the file
    with open(file_name, 'wb') as f:
        # Save the RIRs to the file
        pickle.dump(rirs, f)


if SAVE_audio:
    # Save the RIRs as wav
    import soundfile as sf

    for rir_label, rir_audio in rirs.items():
        sf.write(f"{rir_label}.wav", rir_audio * 0.8, Fs)