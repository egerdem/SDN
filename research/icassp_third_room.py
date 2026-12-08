"""Third room for the ICASSP rebuttal: WASPAA room (6 x 7 x 4 m, alpha = 0.1), paper protocol.

Stage 1 (skipped if the four npz files exist): rimpy-neg10 reference RIRs/EDCs for the four
paper source positions (v3 layout, z = 2 m) and the 4x4 receiver grid (margin 0.5 m, z = 1.5 m),
duration 1.8 s, computed per pair in parallel with the same processing as
generate_paper_data.calculate_and_save_data, saved as results/paper_data/waspaa_FULLGRID_<source>.npz.

Stage 2: SDN, in-sample and held-out c_src / c_global (research/icassp_heldout_receivers.py), plus
Room A's and Room J's in-sample c_global applied unchanged. Writes
results/icassp_rebuttal/third_room_results.json.

Usage: OMP_NUM_THREADS=1 python3 research/icassp_third_room.py --workers N
"""
import os, sys, io, json, time, argparse, contextlib
from multiprocessing import Pool
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import geometry
from analysis import analysis as an
from analysis.spatial_analysis import generate_source_positions, generate_full_receiver_grid
from rir_calculators import calculate_rimpy_rir, rir_normalisation

ROOM = {'display_name': 'WASPAA Room', 'width': 6, 'depth': 7, 'height': 4,
        'source z': 2, 'mic z': 1.5, 'absorption': 0.1}
DURATION, FS = 1.8, 44100
RIMPY = {'info': 'Negative Reflection + 10cm Randomness', 'calculator': 'rimpy',
         'params': {'reflection_sign': -1, 'tw_fractional_delay_length': 0, 'randDist': 0.1, 'rand_seed': 42}}
# In-sample c_global of Rooms A and J (results/icassp_rebuttal/heldout_receivers_results.json)
C_GLOBAL_OTHER = {'A': 3.657414439887421, 'J': 3.780263871258491}
PD = os.path.join(ROOT, 'results', 'paper_data')
OUT = os.path.join(ROOT, 'results', 'icassp_rebuttal', 'third_room_results.json')

SOURCES = [s for s in generate_source_positions(ROOM, 'v3') if s[3] != 'Corner_SourceV3']
RECEIVERS = generate_full_receiver_grid(ROOM['width'], ROOM['depth'], height=ROOM['mic z'], n_x=4, n_y=4, margin=0.5)
npz_path = lambda name: os.path.join(PD, f'waspaa_FULLGRID_{name.lower()}.npz')


def reference_pair(job):
    """One rimpy-neg10 RIR, normalised to the direct sound, with its EDC and RT60 (as calculate_and_save_data)."""
    (sx, sy, sz, _), (rx, ry, _) = job
    room = geometry.Room(ROOM['width'], ROOM['depth'], ROOM['height'])
    room.set_source(sx, sy, sz, signal=geometry.Source.generate_signal('dirac', int(FS * DURATION))['signal'], Fs=FS)
    room.wallAttenuation = [np.sqrt(1 - ROOM['absorption'])] * 6
    room.set_microphone(rx, ry, ROOM['mic z'])
    p = dict(ROOM, reflection=np.sqrt(1 - ROOM['absorption']))
    p.update({'mic x': rx, 'mic y': ry, 'source x': sx, 'source y': sy, 'source z': sz})
    with open(os.devnull, 'w') as dn, contextlib.redirect_stdout(dn):
        rir, _ = calculate_rimpy_rir(p, DURATION, FS, **RIMPY['params'])
        if np.max(np.abs(rir)) > 0:
            rir = next(iter(rir_normalisation(rir, room, FS, normalize_to_first_impulse=True).values()))
        edc, _, _ = an.compute_edc(rir, FS, plot=False)
        rt60 = an.calculate_rt60_from_rir(rir, FS, plot=False)
    return rir, edc, (rt60 if rt60 is not None else np.nan)


def generate(workers):
    os.makedirs(PD, exist_ok=True)
    jobs = [(s, r) for s in SOURCES for r in RECEIVERS]
    res, t0 = [None] * len(jobs), time.time()
    with Pool(workers) as pool:
        for n, (i, out) in enumerate(pool.imap_unordered(_indexed, list(enumerate(jobs))), 1):
            res[i] = out
            print(f'  reference pair {n}/{len(jobs)} done, {time.time() - t0:.0f} s elapsed', file=sys.stderr, flush=True)
    for k, s in enumerate(SOURCES):
        block = res[k * len(RECEIVERS):(k + 1) * len(RECEIVERS)]
        edcs = [e for _, e, _ in block]
        L = max(len(e) for e in edcs)
        np.savez(npz_path(s[3]),
                 receiver_positions=np.array(RECEIVERS), room_params=np.array([ROOM]),
                 source_pos=np.array(s[:3]), Fs=np.array(FS), duration=np.array(DURATION),
                 method_configs=np.array([{'RIMPY-neg10': RIMPY}]),
                 **{'rirs_RIMPY-neg10': np.array([r for r, _, _ in block]),
                    'edcs_RIMPY-neg10': np.array([np.pad(e, (0, L - len(e)), 'constant', constant_values=e[-1]) for e in edcs]),
                    'rt60s_RIMPY-neg10': np.array([t for _, _, t in block])})
        print(f'Saved {npz_path(s[3])}', file=sys.stderr, flush=True)


def _indexed(ij):
    return ij[0], reference_pair(ij[1])


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--workers', type=int, default=os.cpu_count())
    args = ap.parse_args()

    if all(os.path.exists(npz_path(s[3])) for s in SOURCES):
        print('Reference npz files found, skipping stage 1.', file=sys.stderr)
    else:
        print(f'Stage 1: {len(SOURCES) * len(RECEIVERS)} rimpy pairs on {args.workers} workers', file=sys.stderr)
        generate(args.workers)

    from research.icassp_heldout_receivers import analyse_room, pair_rmse, log
    print('Stage 2: SDN / SW-SDN fits', file=sys.stderr)
    r, Ss = analyse_room('W', 'waspaa')
    for rk, c in C_GLOBAL_OTHER.items():
        r[f'c_glob_from_{rk}'] = c
        r[f'rmse_glob_from_{rk}'] = [pair_rmse(S, c).tolist() for S in Ss]
    rt60 = {s[3].lower(): np.load(npz_path(s[3]))['rt60s_RIMPY-neg10'].tolist() for s in SOURCES}
    V, Sw = ROOM['width'] * ROOM['depth'] * ROOM['height'], 2 * (ROOM['width'] * ROOM['depth'] + ROOM['width'] * ROOM['height'] + ROOM['depth'] * ROOM['height'])
    out = {'room': ROOM, 'duration_s': DURATION, 'Fs': FS,
           'sources': {s[3].lower(): list(s[:3]) for s in SOURCES}, 'receivers': [list(x) for x in RECEIVERS],
           'T60_sabine_s': 0.161 * V / (ROOM['absorption'] * Sw),
           'rt60_reference_per_pair_s': rt60, 'W': r}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)

    m = lambda k: np.array(r[k]).mean(axis=1)
    log('\nWASPAA room (mean 0-50 ms EDC-RMSE in dB over 16 receivers per source; Avg over 64 pairs)')
    log('scheme'.ljust(26) + ''.join(s[:10].rjust(12) for s in r['sources']) + 'Avg'.rjust(8))
    for lab, k in [('SDN', 'sdn'), ('c_global in-sample', 'rmse_glob_in'), ('c_global held-out rx', 'rmse_glob_ho'),
                   ('c_global from Room A', 'rmse_glob_from_A'), ('c_global from Room J', 'rmse_glob_from_J'),
                   ('c_src in-sample', 'rmse_src_in'), ('c_src held-out rx', 'rmse_src_ho')]:
        v = m(k); log(lab.ljust(26) + ''.join(f'{x:12.3f}' for x in v) + f'{v.mean():8.3f}')
    log(f'c_src in-sample {np.round(r["c_src_in"], 3).tolist()}, c_global {r["c_glob_in"]:.3f}')
    log(f'\nSaved {OUT}')
