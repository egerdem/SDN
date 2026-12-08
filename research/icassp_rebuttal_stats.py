"""Spread and paired tests for the ICASSP Table 1 schemes, plus the held-out and cross-room rows.

Scalar schemes (SDN, c_global, c_src, held-out, cross-room) come from
results/icassp_rebuttal/heldout_receivers_results.json (research/icassp_heldout_receivers.py).
Per-wall vector schemes are read from the stored per-receiver results that produced Table 1.
Writes icassp_rebuttal_results.json, table_rebuttal.txt and table_rebuttal.tex to results/icassp_rebuttal/.
"""
import os, re, json
import numpy as np
from scipy.stats import wilcoxon

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PD = os.path.join(ROOT, 'results', 'paper_data')
OUTDIR = os.path.join(ROOT, 'results', 'icassp_rebuttal')
SOURCES = ['center_source', 'lower_left_source', 'top_middle_source', 'upper_right_source']
SRC_LABEL = {'center_source': 'Centre', 'lower_left_source': 'Low-Left', 'top_middle_source': 'Top-Mid.', 'upper_right_source': 'Up.-Right'}
ROOM_PREFIX = {'A': 'aes', 'J': 'journal'}
OTHER = {'A': 'J', 'J': 'A'}
VEC_FILES = {
    'A': {'wall_glob': ['optimization_fullgrid_aes_room_wall_c_ref_RIMPY-neg10.txt'],
          'wall_src': [f'optimization_aes_room_{s}_fullgrid_wall_c_ref_RIMPY-neg10.txt' for s in ('center', 'lower', 'top', 'upper')]},
    'J': {'wall_glob': ['optimization_journal_room_globNODE_multi_FULLGRID_wall_c_ref_RIMPY-neg10.txt'],
          'wall_src': [f'optimization_journal_room_globNODE_{s}_FULLGRID_wall_c_ref_RIMPY-neg10.txt' for s in ('center', 'lower', 'top', 'upper')]},
}


def tag_of(col):
    c = col.lower()
    for key, tag in (('center', 'center_source'), ('lower left', 'lower_left_source'),
                     ('top middle', 'top_middle_source'), ('upper right', 'upper_right_source')):
        if key in c:
            return tag


def read_vector_file(fname):
    """Return ({source_tag: 16 per-receiver RMSEs}, c_vector) from a stored wall c-vector result file."""
    lines = open(os.path.join(PD, fname)).read().splitlines()
    cvec = json.loads(re.search(r'Optimal c vector: (\[[^\]]*\])', '\n'.join(lines)).group(1))
    cols = [c.strip() for c in next(l for l in lines if l.startswith('Method')).split('|')[1:]]
    out = {tag_of(c): np.zeros(16) for c in cols if tag_of(c)}
    for l in lines:
        if l.startswith('Receiver'):
            k = int(l.split()[1]) - 1
            vals = [float(v) for v in l.split('|')[1:]]
            for c, v in zip(cols, vals):
                if tag_of(c):
                    out[tag_of(c)][k] = v
    return out, cvec


def wtest(a, b):
    r = wilcoxon(a, b, alternative='two-sided')
    d = a - b
    return {'mean_diff_dB': float(d.mean()), 'n_pairs': int(d.size), 'n_lower': int((d < 0).sum()),
            'W': float(r.statistic), 'p': float(r.pvalue)}


ho = json.load(open(os.path.join(OUTDIR, 'heldout_receivers_results.json')))
rooms = {}
for rk, prefix in ROOM_PREFIX.items():
    with np.load(os.path.join(PD, f'{prefix}_FULLGRID_center_source.npz'), allow_pickle=True) as d:
        rp = d['room_params'][0]
    h = ho[rk]
    E = {  # scheme -> (4 x 16) per-pair errors, per-source c description
        'SDN': (np.array(h['sdn']), [1.0] * 4),
        'c_global': (np.array(h['rmse_glob_in']), [h['c_glob_in']] * 4),
        'c_global_heldout_rx': (np.array(h['rmse_glob_ho']), [h['c_glob_ho']] * 4),
        'c_global_from_other_room': (np.array(h['rmse_glob_from_other']), [h['c_glob_from_other']] * 4),
        'c_src': (np.array(h['rmse_src_in']), h['c_src_in']),
        'c_src_heldout_rx': (np.array(h['rmse_src_ho']), h['c_src_ho']),
    }
    g, gvec = read_vector_file(VEC_FILES[rk]['wall_glob'][0])
    E['c_wall_glob'] = (np.array([g[s] for s in SOURCES]), [gvec] * 4)
    ws, wvec = {}, {}
    for f in VEC_FILES[rk]['wall_src']:
        r, v = read_vector_file(f)
        (s,) = r.keys(); ws[s] = r[s]; wvec[s] = v
    E['c_wall_src'] = (np.array([ws[s] for s in SOURCES]), [wvec[s] for s in SOURCES])

    rows = {}
    for k, (e, c) in E.items():
        rows[k] = {'c_per_source': c,
                   'mean_per_source': e.mean(axis=1).tolist(), 'std_per_source': e.std(axis=1, ddof=1).tolist(),
                   'avg_mean': float(e.mean()), 'avg_std': float(e.std(ddof=1)), 'per_pair': e.tolist()}
    flat = {k: e.ravel() for k, (e, _) in E.items()}
    tests = {f'{k} vs SDN': wtest(flat[k], flat['SDN']) for k in E if k != 'SDN'}
    tests['c_src vs c_global'] = wtest(flat['c_src'], flat['c_global'])
    tests['c_src vs c_wall_glob'] = wtest(flat['c_src'], flat['c_wall_glob'])
    tests['c_wall_src vs c_src'] = wtest(flat['c_wall_src'], flat['c_src'])
    rooms[rk] = {'room': {k: rp[k] for k in ('display_name', 'width', 'depth', 'height', 'absorption')},
                 'source_order': SOURCES, 'receiver_folds': h['folds'], 'rows': rows, 'paired_tests': tests}

out = {
    'description': 'ICASSP 2027 paper 15082 rebuttal analyses: Table 1 with spread, held-out receivers, cross-room c_global, paired tests.',
    'metric': 'RMS difference between SW-SDN and reference EDCs over 0-50 ms (dB); reference: rimpy randomised ISM, 10 cm jitter, negative reflection coefficients (RIMPY-neg10).',
    'configurations': '4 source positions x 4x4 receiver grid per room (64 pairs), as in the paper.',
    'experiments': {
        'table1_reproduction': 'SDN, c_global and c_src refitted with the current code (bounded Brent, c in [1,7], xatol 1e-3, maxiter 20); c values and RMSEs match Table 1 to the printed precision. c_wall_glob and c_wall_src per-receiver values read from the stored result files that produced Table 1 (not recomputed): '
                               + ', '.join(sum([VEC_FILES[r]['wall_glob'] + VEC_FILES[r]['wall_src'] for r in VEC_FILES], [])),
        'heldout_receivers': 'Two folds of 8 receivers; fold 0 = receivers whose x and y grid indices are both outer or both inner, fold 1 = the rest, so mirror-symmetric receivers stay in the same fold. c fitted on one fold with the same Brent search, evaluated on the other fold, then swapped; each receiver is scored once with a c it did not help fit. c_src: per source (8 pairs per fit); c_global: all 4 sources (32 pairs per fit). c_per_source lists the two fold fits [fit on fold 0, fit on fold 1].',
        'cross_room_c_global': 'In-sample c_global of the other room applied unchanged to all 64 pairs (Room A evaluated at c = 3.780 from Room J; Room J at c = 3.657 from Room A).',
        'spread': 'Sample standard deviation (ddof = 1) of the per-pair EDC-RMSE over the 16 receivers of each source and over the 64 pairs of each room.',
        'paired_tests': 'Two-sided Wilcoxon signed-rank test (scipy.stats.wilcoxon, default settings) on the 64 per-pair errors of each room, paired by source-receiver pair. n_lower = pairs where the first scheme has lower error. p-values not corrected for multiple comparisons. Pairs are not fully independent: for the centre and top-middle sources, mirror-symmetric receivers give near-identical errors.',
    },
    'rooms': rooms,
}
with open(os.path.join(OUTDIR, 'icassp_rebuttal_results.json'), 'w') as f:
    json.dump(out, f, indent=1)

# ---------- plain table ----------
ROWS = [('SDN', 'SDN'), ('c_global', 'c_global'), ('c_global_heldout_rx', 'c_global, held-out rx'),
        ('c_global_from_other_room', 'c_global from other room'), ('c_src', 'c_src'),
        ('c_src_heldout_rx', 'c_src, held-out rx'), ('c_wall_glob', 'c_wall-glob'), ('c_wall_src', 'c_wall-src')]


def cfmt(c, k):
    if k in ('c_wall_glob', 'c_wall_src'):
        return 'vec'
    if k == 'c_src_heldout_rx':
        return '/'.join(f'{x:.2f}' for x in c)
    if k == 'c_global_heldout_rx':
        return '/'.join(f'{x:.2f}' for x in c)
    return f'{c:.2f}'


txt = ['Mean 0-50 ms EDC-RMSE (dB) +- sample std over receivers. Reference: RIMPY-neg10.',
       'Per-source cells: c | mean +- std over 16 receivers. Avg: mean +- std over 64 pairs.', '']
for rk in ('A', 'J'):
    R = rooms[rk]['rows']
    txt.append(f"Room {rk} ({rooms[rk]['room']['width']}x{rooms[rk]['room']['depth']}x{rooms[rk]['room']['height']} m, alpha={rooms[rk]['room']['absorption']})")
    txt.append('Scheme'.ljust(26) + ''.join(SRC_LABEL[s].center(24) for s in SOURCES) + 'Avg'.center(14))
    for k, lab in ROWS:
        r = R[k]
        cells = ''.join(f"{cfmt(c, k):>11} {m:.2f}+-{sd:.2f} " for c, m, sd in zip(r['c_per_source'], r['mean_per_source'], r['std_per_source']))
        txt.append(lab.ljust(26) + cells + f"  {r['avg_mean']:.2f}+-{r['avg_std']:.2f}")
    txt.append('')
    txt.append('Paired tests (two-sided Wilcoxon signed-rank, n = 64 pairs):')
    for t, v in rooms[rk]['paired_tests'].items():
        txt.append(f"  {t:<36} mean diff {v['mean_diff_dB']:+.3f} dB, lower in {v['n_lower']}/{v['n_pairs']} pairs, p = {v['p']:.2e}")
    txt.append('')
open(os.path.join(OUTDIR, 'table_rebuttal.txt'), 'w').write('\n'.join(txt))
print('\n'.join(txt))

# ---------- LaTeX table (Table 1 layout; Avg column with std; new rows marked) ----------
TEX_LAB = {'SDN': 'SDN', 'c_global': r'$c_{\text{global}}$',
           'c_global_heldout_rx': r'$c_{\text{global}}^{\dagger}$',
           'c_global_from_other_room': r'$c_{\text{global}}^{\ddagger}$',
           'c_src': r'$c_{\text{src}}$', 'c_src_heldout_rx': r'$c_{\text{src}}^{\dagger}$',
           'c_wall_glob': r'$\mathbf{c}_{\text{wall-glob}}$', 'c_wall_src': r'$\mathbf{c}_{\text{wall-src}}$'}


def tex_c(c, k):
    if k in ('c_wall_glob', 'c_wall_src'):
        return 'Vec.'
    if k in ('c_src_heldout_rx', 'c_global_heldout_rx'):
        return '--'
    return '1' if abs(c - 1) < 5e-3 else f'{c:.2f}'


tex = [r'\begin{table}[h]', r'    \centering',
       r'    \caption{Optimised source weights and mean 0--50 ms EDC-RMSE (dB) over the 16 receivers of each source; Avg.: mean $\pm$ standard deviation over the 64 source--receiver pairs. Reference: ISM. $\dagger$: $c$ fitted on one half of the receiver grid and evaluated on the other half (two folds). $\ddagger$: $c_{\text{global}}$ of the other room applied unchanged. For vector schemes, the 6-dimensional optimized weights are omitted for brevity.}',
       r'    \label{tab:optim}', r'    \renewcommand{\arraystretch}{1.1}', r'    \setlength{\tabcolsep}{1.0pt}',
       r'    \begin{tabular}{l | cc cc cc cc c }', r'        \toprule',
       r'        & \multicolumn{2}{c}{Centre} & \multicolumn{2}{c}{Low-Left} & \multicolumn{2}{c}{Top-Mid.} & \multicolumn{2}{c}{Up.-Right} & \textbf{Avg.} \\',
       r'        \textbf{Scheme} & $c$ & RMSE & $c$ & RMSE & $c$ & RMSE & $c$ & RMSE & \textbf{RMSE} \\']
for rk in ('A', 'J'):
    R = rooms[rk]['rows']
    tex += [r'        \midrule', rf'        \multicolumn{{10}}{{l}}{{\textbf{{Room {rk}}}}} \\', r'        \midrule']
    for k, _ in ROWS:
        r = R[k]
        cells = ' & '.join(f"{tex_c(c, k)} & {m:.2f}" for c, m in zip(r['c_per_source'], r['mean_per_source']))
        tex.append(f"        {TEX_LAB[k]} & {cells} & {r['avg_mean']:.2f}{{\\scriptsize$\\pm${r['avg_std']:.2f}}} \\\\")
tex += [r'        \bottomrule', r'    \end{tabular}', r'\end{table}']
open(os.path.join(OUTDIR, 'table_rebuttal.tex'), 'w').write('\n'.join(tex) + '\n')
print(f'\nWrote {OUTDIR}/icassp_rebuttal_results.json, table_rebuttal.txt, table_rebuttal.tex')
