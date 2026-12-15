"""Package, coalition and hold-up calculations for 2022 under the baseline completion (Section 9; Appendix D).
Outputs:
  output/package.csv   the 50 targeted checks as one package: participants, share of the package's value going to participants
                       (all-or-nothing entry), share covered by the gains that depend on participants' own checks, pi_i(A)
                       (partial entry), gap before and after
  output/holdup.csv    gap with all candidates; EU-28 reachable gap; for Ukraine, Costa Rica, Germany and France the gap when
                       every candidate without the country is built (the cap) and lambda_hat of the indispensability theorem"""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
import scipy.linalg as sla

A = Architecture(membership(), 2022)
comp = set(completion()); added = A.complete('given', given=comp)
B0 = np.array([A.Q.T @ A.bvec(t) for t in sorted(A.T | comp)])
H0 = B0.T @ B0; w, V = np.linalg.eigh(H0); Hinv = V @ np.diag(1/w) @ V.T
n = len(A.nodes); inc = np.zeros((n, A.nE))
for (x, z), i in A.ei.items(): inc[A.ni[x], i] = 1; inc[A.ni[z], i] = 1

# package: country i's fall in exposure when a set of checks is added (Woodbury), on links
pkg = [tuple(sorted(r)) for r in pd.read_csv(OUT/'targeted_checks.csv')[['a', 'b', 'c']].values]
Bk = np.array([A.Q.T @ A.bvec(t) for t in pkg]).T
def gains(sub):
    if len(sub) == 0: return np.zeros(n)
    Bs = Bk[:, sub]; Us = Hinv @ Bs; Gs = Bs.T @ Us
    W = Us @ np.linalg.solve(np.eye(len(sub)) + Gs, Us.T)          # fall in H^{-1} on C
    return inc @ np.einsum('ij,ej,ei->e', W, A.Q, A.Q)                # diagonal on links, summed over each country's links
g = gains(list(range(len(pkg)))); S = g.sum()
part = sorted({x for t in pkg for x in t}); P = np.isin(np.array(A.nodes), part)
pi = np.zeros(n)
for x in part:
    keep = [k for k, t in enumerate(pkg) if x not in t]; pi[A.ni[x]] = g[A.ni[x]] - gains(keep)[A.ni[x]]
gap_after = np.linalg.eigvalsh(H0 + Bk @ Bk.T)[0]
pack = dict(checks=len(pkg), participants=int(P.sum()), package_value=S, participants_share=g[P].sum()/S,
            partial_entry_share=pi.sum()/S, gap_before=w[0], gap_after=gap_after)
pd.Series(pack).to_csv(OUT/'package.csv', header=['value']); print(pd.Series(pack).round(4).to_string())

# coalitions and hold-up
rest = [i for i in range(len(A.cand)) if i not in added]
Bc = A.Cb[rest]; cand = [A.cand[i] for i in rest]
rows = [dict(case='all economies', gap=np.linalg.eigvalsh(H0 + Bc.T @ Bc)[0], lambda_hat=np.nan)]
EU = set('AUT BEL BGR HRV CYP CZE DNK EST FIN FRA DEU GRC HUN IRL ITA LVA LTU LUX MLT NLD POL PRT ROU SVK SVN ESP SWE GBR'.split())
Ce = [k for k, t in enumerate(cand) if set(t) <= EU]
rows.append(dict(case='EU-28 builds every candidate among its members', gap=np.linalg.eigvalsh(H0 + Bc[Ce].T @ Bc[Ce])[0],
                 lambda_hat=np.nan))
LGp = np.linalg.pinv(A.D.T @ A.D)                                     # pseudo-inverse of the Laplacian of the bilateral graph
for x in ['UKR', 'CRI', 'DEU', 'FRA']:
    Cx = [k for k, t in enumerate(cand) if x not in t]
    cap = np.linalg.eigvalsh(H0 + Bc[Cx].T @ Bc[Cx])[0]
    Pn = sorted(A.adj[x]); pidx = {p: i for i, p in enumerate(Pn)}; k = len(Pn); Lx = np.zeros((k, k))
    for t in A.T | comp:                                              # partner graph of x in the starting architecture
        if x in t:
            j, l = [c for c in t if c != x]; a, b = pidx[j], pidx[l]
            Lx[a, a] += 1; Lx[b, b] += 1; Lx[a, b] -= 1; Lx[b, a] -= 1
    Mx = LGp[np.ix_([A.ni[p] for p in Pn], [A.ni[p] for p in Pn])]
    Z = np.linalg.svd(np.ones((1, k)))[2][1:].T                       # vectors on x's partners summing to zero
    lam = sla.eigh(Z.T @ Lx @ Z, Z.T @ (np.eye(k) - Mx) @ Z, eigvals_only=True)[0]
    rows.append(dict(case=f'without {x}', gap=cap, lambda_hat=lam))
h = pd.DataFrame(rows); h.to_csv(OUT/'holdup.csv', index=False); print(h.round(4).to_string())
