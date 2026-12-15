"""Values and shares of the 6,164 remaining candidates in 2022 under the baseline completion (Section 9; Appendix D).
Outputs:
  output/candidate_values.csv   one row per candidate: q, R, S, members' gain, s, omega = s R / q^2, largest response on a
                                member's link relative to q, first-order effect on the weakest direction
  output/decomposition_deciles.csv  medians of q, R, omega, s within deciles of the first-order effect (Appendix D; deciles not tabulated in the paper)
  output/values_summary.csv     link multiplicity, ranges, top deciles of S, regression of log s on log q and log R"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *

A = Architecture(membership(), 2022)
added = A.complete('given', given=completion())
d, gap, u, keep = A.values(added)
d['omega'] = d.s*d.R/d.q**2
d['maxloc_over_q'] = [np.abs(u[k, A.nu[i] > 0]).max() for k, i in enumerate(keep)]/d.q
d.to_csv(OUT/'candidate_values.csv', index=False)

dec = pd.qcut(d.first_order.rank(method='first'), 10, labels=False) + 1
t6 = d.groupby(dec)[['q', 'R', 'omega', 's']].median(); t6.index.name = 'decile'
t6.to_csv(OUT/'decomposition_deciles.csv'); print(t6.round(3).to_string())

decS = pd.qcut(d.S.rank(method='first'), 10, labels=False) + 1
mult = np.zeros(A.nE)
for t in sorted(A.T) + [A.cand[i] for i in added]:
    x, y, z = t
    for e in ((x, y), (x, z), (y, z)): mult[A.ei[e]] += 1
X = np.column_stack([np.ones(len(d)), np.log(d.q), np.log(d.R)]); b, *_ = np.linalg.lstsq(X, np.log(d.s), rcond=None)
r2 = 1 - ((np.log(d.s) - X @ b)**2).sum()/((np.log(d.s) - np.log(d.s).mean())**2).sum()
summ = dict(gap=gap, candidates=len(d), link_multiplicity_median=np.median(mult), link_multiplicity_max=mult.max(),
            memgain_min=d.memgain.min(), memgain_max=d.memgain.max(), omega_min=d.omega.min(), omega_max=d.omega.max(),
            maxloc_over_q_max=d.maxloc_over_q.max(),
            share_bottom_half_median=d[dec <= 5].s.median(),
            share_topS_decile8=d[decS == 8].s.median(), share_topS_decile9=d[decS == 9].s.median(),
            share_topS_decile10=d[decS == 10].s.median(), spearman_S_s=d.S.rank().corr(d.s.rank()),
            reg_logq=b[1], reg_logR=b[2], reg_R2=r2)
pd.Series(summ).to_csv(OUT/'values_summary.csv', header=['value']); print(pd.Series(summ).round(4).to_string())
