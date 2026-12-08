"""Held-out-receiver and cross-room check for the ICASSP Table 1 (Rooms A and J).

Folds keep mirror-symmetric receivers together: fold 0 = receivers whose x and y grid
indices are both outer or both inner; fold 1 = the rest. c is fitted on one fold with the
same bounded Brent search as the paper and scored on the other fold, then the folds swap.
"""
import os, sys, io, json, contextlib
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import geometry
from research.optimisation_singleC import compute_spatial_rmse, optimize_minimize_scalar

ROOMS = {'A': 'aes', 'J': 'journal'}
SOURCES = ['center_source', 'lower_left_source', 'top_middle_source', 'upper_right_source']
BASE_CFG = {'enabled': True, 'info': 'c_optimized', 'flags': {'specular_source_injection': True}}
BOUNDS = (1.0, 7.0)
OUT = os.path.join(ROOT, 'results', 'icassp_rebuttal', 'heldout_receivers_results.json')


def log(*a):
    print(*a, file=sys.stderr, flush=True)


def setup(prefix, src):
    with np.load(f'results/paper_data/{prefix}_FULLGRID_{src}.npz', allow_pickle=True) as d:
        rp = d['room_params'][0]; sp = d['source_pos']; rx = d['receiver_positions']
        Fs = int(d['Fs']); dur = float(d['duration']); ref = d['edcs_RIMPY-neg10']
    room = geometry.Room(rp['width'], rp['depth'], rp['height'])
    room.set_source(*sp, signal=geometry.Source.generate_signal('dirac', int(Fs * dur))['signal'], Fs=Fs)
    rp['reflection'] = np.sqrt(1 - rp['absorption'])
    room.wallAttenuation = [rp['reflection']] * 6
    return dict(room=room, rp=rp, rx=rx, ref=ref, Fs=Fs, dur=dur, name=f'{prefix}_FULLGRID_{src}')


_memo = {}
def pair_rmse(S, c):
    key = (S['name'], round(float(np.squeeze(c)), 4))
    if key not in _memo:
        with contextlib.redirect_stdout(io.StringIO()):
            _, ind = compute_spatial_rmse(c, S['room'], S['rp'], BASE_CFG, S['ref'], S['rx'], S['dur'],
                                          S['Fs'], 50, S['name'], return_individual=True)
        _memo[key] = np.array(ind)
    return _memo[key]


def folds(rx):
    xs, ys = np.unique(np.round(rx[:, 0], 6)), np.unique(np.round(rx[:, 1], 6))
    outer = lambda v, vals: np.isclose(v, vals[0]) or np.isclose(v, vals[-1])
    f0 = np.array([outer(x, xs) == outer(y, ys) for x, y in rx[:, :2]])
    return [np.where(f0)[0], np.where(~f0)[0]]


def fit(sets):  # sets: list of (S, idx)
    res = optimize_minimize_scalar(lambda c: np.mean(np.concatenate([pair_rmse(S, c)[i] for S, i in sets])), BOUNDS)
    return float(res.x)


def analyse_room(rk, prefix):
    """SDN, in-sample and held-out c_src / c_global for one room. Returns (results dict, source setups)."""
    Ss = [setup(prefix, s) for s in SOURCES]
    F = folds(Ss[0]['rx'])
    log(f'Room {rk}: fold0 rx {F[0].tolist()}, fold1 rx {F[1].tolist()}')
    r = {'folds': [f.tolist() for f in F], 'sources': SOURCES}
    r['sdn'] = [pair_rmse(S, 1.0).tolist() for S in Ss]
    # in-sample (as in Table 1)
    allidx = np.arange(16)
    r['c_src_in'] = [fit([(S, allidx)]) for S in Ss]
    r['rmse_src_in'] = [pair_rmse(S, c).tolist() for S, c in zip(Ss, r['c_src_in'])]
    r['c_glob_in'] = fit([(S, allidx) for S in Ss])
    r['rmse_glob_in'] = [pair_rmse(S, r['c_glob_in']).tolist() for S in Ss]
    log(f'  in-sample c_src {np.round(r["c_src_in"], 3)}, c_glob {r["c_glob_in"]:.3f}')
    # held-out receivers
    r['c_src_ho'], r['rmse_src_ho'] = [], []
    for S in Ss:
        cs, e = [], np.zeros(16)
        for k in (0, 1):
            c = fit([(S, F[k])]); cs.append(c)
            e[F[1 - k]] = pair_rmse(S, c)[F[1 - k]]
        r['c_src_ho'].append(cs); r['rmse_src_ho'].append(e.tolist())
    r['c_glob_ho'], E = [], np.zeros((4, 16))
    for k in (0, 1):
        c = fit([(S, F[k]) for S in Ss]); r['c_glob_ho'].append(c)
        for j, S in enumerate(Ss):
            E[j, F[1 - k]] = pair_rmse(S, c)[F[1 - k]]
    r['rmse_glob_ho'] = E.tolist()
    log(f'  held-out c_src folds {np.round(r["c_src_ho"], 3).tolist()}, c_glob folds {np.round(r["c_glob_ho"], 3).tolist()}')
    return r, Ss


if __name__ == '__main__':
    out, setups = {}, {}
    for rk, prefix in ROOMS.items():
        out[rk], setups[rk] = analyse_room(rk, prefix)

    # cross-room: apply the other room's in-sample c_global
    for rk, other in (('A', 'J'), ('J', 'A')):
        c = out[other]['c_glob_in']
        out[rk]['c_glob_from_other'] = c
        out[rk]['rmse_glob_from_other'] = [pair_rmse(S, c).tolist() for S in setups[rk]]

    with open(OUT, 'w') as f:
        json.dump(out, f, indent=1)

    # summary
    for rk in ('A', 'J'):
        r = out[rk]
        m = lambda k: np.array(r[k]).mean(axis=1)
        log(f'\nRoom {rk}  (mean 0-50 ms EDC-RMSE in dB over 16 receivers per source; Avg over 64 pairs)')
        log('scheme'.ljust(26) + ''.join(s[:10].rjust(12) for s in SOURCES) + 'Avg'.rjust(8))
        for lab, k in [('SDN', 'sdn'), ('c_global in-sample', 'rmse_glob_in'), ('c_global held-out rx', 'rmse_glob_ho'),
                       ('c_global from other room', 'rmse_glob_from_other'), ('c_src in-sample', 'rmse_src_in'),
                       ('c_src held-out rx', 'rmse_src_ho')]:
            v = m(k); log(lab.ljust(26) + ''.join(f'{x:12.3f}' for x in v) + f'{v.mean():8.3f}')
    log(f'\nSaved {OUT}')
