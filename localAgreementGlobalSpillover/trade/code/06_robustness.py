"""Robustness to the completion (Section 9; Appendix E, Table 6).
Completions: the baseline (2022: the 76 checks of 02_architecture_2022.py; base years: the formation test, 05_formation.py),
five random-order completions
(seeds 1-5), and no completion with H + eps I (eps = 0.001, 0.01). For 2022: gap, median share s in the top three deciles of S,
rank correlation of S and s. For each random or background alternative, the formation regression of Table 4 (first row) in every base year.
Also: how localized the weakest directions are (links and countries carrying half of their weight).
Outputs: output/table6_robustness.csv, output/weakest_directions.csv"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

m = membership(); reg = regions(); ctry = sorted(reg); ci = {c: i for i, c in enumerate(ctry)}
arch = {y: Architecture(m, y) for y in YEARS + [2022]}
specs = [('reference', 0, 0.0)] + [('random', k, 0.0) for k in range(1, 6)] + [('reg', 0, 0.001), ('reg', 0, 0.01)]
mult = {}
for y0 in YEARS:
    cnt = {}
    for _, g in active(m, y0).groupby('base_treaty'):
        for p in itertools.combinations(sorted(set(g.iso3)), 2): cnt[p] = cnt.get(p, 0) + 1
    mult[y0] = cnt

def run(y, mode, seed, eps):
    A = arch[y]
    added = set() if mode == 'reg' else A.complete('given', given=completion()) if mode == 'reference' else A.complete(mode, seed)
    d, gap, _, _ = A.values(added, eps); return d, gap, len(added)

rows = []
for mode, seed, eps in specs:
    lab = {'reference': 'baseline', 'greedy': 'second greedy', 'random': f'random, seed {seed}', 'reg': f'background, eps={eps}'}[mode]
    d, gap, na = run(2022, mode, seed, eps)
    dec = pd.qcut(d.S.rank(method='first'), 10, labels=False) + 1; med = d.groupby(dec).s.median()
    r = dict(completion=lab, added=na, gap=gap, top3_shares=' '.join(f'{med[k]:.3f}' for k in (8, 9, 10)),
             rank_corr_S_s=d.S.rank().corr(d.s.rank()))
    if mode != 'reference':
        ps = []
        for y0 in YEARS:
            dy, _, _ = run(y0, mode, seed, eps); _, T5 = complex_of(m, y0 + 5)
            tri = [tuple(c.split()) for c in dy.cand]
            dy['year'] = y0; dy['formed5'] = [int(t in T5) for t in tri]
            dy['minmult'] = [min(mult[y0][p] for p in itertools.combinations(t, 2)) for t in tri]
            dy['samereg'] = [int(len({reg[c] for c in t}) == 1) for t in tri]; ps.append(dy)
        P = pd.concat(ps, ignore_index=True); n = len(P); M = np.zeros((n, len(ctry)))
        for k, c in enumerate(P.cand):
            for x in c.split(): M[k, ci[x]] = 1
        W = np.column_stack([(P.year == y).astype(float) for y in YEARS])
        F = np.column_stack([M*W[:, [j]] for j in range(len(YEARS))]); F = F[:, F.sum(0) > 0]
        F = np.column_stack([F, P[['minmult', 'samereg']].values.astype(float)])
        b, se = triadic_ols(P.formed5.values.astype(float), np.column_stack([np.log(P.S), P.s]), F, M)
        r.update(N=n, b_s=b[1], se_s=se[1])
    rows.append(r); print(r, flush=True)
pd.DataFrame(rows).to_csv(OUT/'table6_robustness.csv', index=False)

A = arch[2022]; out = []
def half(v, by_country=False):
    if by_country:
        mass = np.zeros(len(A.nodes))
        for (x, z), i in A.ei.items(): mass[A.ni[x]] += v[i]**2; mass[A.ni[z]] += v[i]**2
        p = np.sort(mass)[::-1]
    else: p = np.sort(v**2)[::-1]
    return int(np.searchsorted(np.cumsum(p/p.sum()), 0.5) + 1)
for lab, added, eps in [('baseline', A.complete('given', given=completion()), 0.0), ('random, seed 1', A.complete('random', 1), 0.0),
                        ('background, eps=0.01', set(), 0.01)]:
    H = A.H0 + (A.Cb[sorted(added)].T @ A.Cb[sorted(added)] if added else 0) + eps*np.eye(A.H0.shape[0])
    w, V = np.linalg.eigh(H)
    for j in range(5):
        v = A.Q @ V[:, j]; out.append(dict(completion=lab, rank=j+1, eigenvalue=w[j], links_for_half=half(v), countries_for_half=half(v, True)))
pd.DataFrame(out).to_csv(OUT/'weakest_directions.csv', index=False); print(pd.DataFrame(out).round(4).to_string())
