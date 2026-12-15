"""Formation test (Section 9, Table 4; Appendix E).
For base years 2000, 2005, 2010 and 2015: build the architecture of the agreements in force, make it coherent with the greedy
completion (Architecture.complete, mode 'greedy': the rule of the baseline
completion of 2022), compute S and s for every remaining candidate, and record whether an agreement in force five years
later (or in 2022) contains its three members. Linear probability models of formation on log S and s with member-by-window fixed
effects and controls (smallest number of agreements on the candidate's three links; all three members in one region), standard
errors allowing correlation between candidates that share a member.
Outputs: output/formation_panel.csv (one row per candidate and base year), output/table4_formation.csv (all specifications)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

m = membership(); reg = regions(); panels = []
for y0 in YEARS:
    A = Architecture(m, y0); added = A.complete('greedy')
    d, gap, _, _ = A.values(added)
    _, T5 = complex_of(m, y0 + 5); _, T22 = complex_of(m, 2022)
    tri = [tuple(c.split()) for c in d.cand]
    d['year'] = y0; d['formed5'] = [int(t in T5) for t in tri]; d['formed22'] = [int(t in T22) for t in tri]
    cnt = {}
    for _, g in active(m, y0).groupby('base_treaty'):
        for p in itertools.combinations(sorted(set(g.iso3)), 2): cnt[p] = cnt.get(p, 0) + 1
    d['minmult'] = [min(cnt[p] for p in itertools.combinations(t, 2)) for t in tri]
    d['samereg'] = [int(len({reg[c] for c in t}) == 1) for t in tri]
    print(y0, 'links', A.nE, 'added', len(added), 'gap', round(gap, 4), 'candidates', len(d), 'formed', round(d.formed5.mean(), 3),
          flush=True)
    panels.append(d)
P = pd.concat(panels, ignore_index=True); P.to_csv(OUT/'formation_panel.csv', index=False)

ctry = sorted(reg); ci = {c: i for i, c in enumerate(ctry)}; n = len(P); M = np.zeros((n, len(ctry)))
for k, c in enumerate(P.cand):
    for x in c.split(): M[k, ci[x]] = 1
W = np.column_stack([(P.year == y).astype(float) for y in YEARS])
MW = np.column_stack([M*W[:, [j]] for j in range(len(YEARS))]); MW = MW[:, MW.sum(0) > 0]
F = np.column_stack([MW, P[['minmult', 'samereg']].values.astype(float)])
P['lS'] = np.log(P.S)
P['S_rank'] = P.groupby('year').S.rank(pct=True); P['s_rank'] = P.groupby('year').s.rank(pct=True)
y5 = P.formed5.values.astype(float); y22 = P.formed22.values.astype(float); Xb = P[['lS', 's']].values
rows = []
def add(lab, y, X, F, sub=None):
    idx = np.arange(n) if sub is None else np.where(sub)[0]
    b, se = triadic_ols(y[idx], X[idx], F[idx], M[idx])
    rows.append(dict(spec=lab, N=len(idx), formation_rate=y[idx].mean(), b_logS=b[0], se_logS=se[0], b_s=b[1], se_s=se[1]))
add('all windows', y5, Xb, F)
add('without 2000-05', y5, Xb, F, P.year.values != 2000)
add('formed by 2022 (windows to 2010)', y22, Xb, F, P.year.values < 2015)
add('controlling for log q', y5, Xb, np.column_stack([F, np.log(P.q.values)]))
for yy in YEARS: add(f'window {yy} only', y5, Xb, F, P.year.values == yy)
add('percentile ranks', y5, P[['S_rank', 's_rank']].values, F)
R = pd.DataFrame(rows); R.to_csv(OUT/'table4_formation.csv', index=False)
pd.set_option('display.width', 200); print(R.round(4).to_string())
print('standard deviation of s:', round(P.s.std(), 3))
