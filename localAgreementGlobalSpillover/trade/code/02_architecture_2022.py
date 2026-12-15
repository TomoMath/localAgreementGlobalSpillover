"""The 2022 architecture, its completion and the targeted design (Section 9; Appendices D and E).
Outputs:
  output/architecture_2022.csv    links, clustering, checked triangles, uncovered cycles (over F2 and over the reals), candidates
  data/derived/completion_checks.csv  the 76 checks of the baseline completion, in order of addition
  output/targeted_design.csv      gap after 76 + k checks, targeted versus random (mean of 8 draws), k = 10, 25, 50
  output/targeted_checks.csv      the first 50 targeted checks (the package of Appendix D)
Completion: repeatedly add the candidate whose boundary has the largest component outside the span of the checks already present.
Targeted design: repeatedly add the candidate with the largest squared component along the current weakest direction.
Run time: a few minutes (dense eigendecompositions of a 1,771 x 1,771 matrix)."""
import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from common import *
import scipy.linalg as sl

m = membership(); E, T = complex_of(m, 2022)
V = sorted({x for e in E for x in e}); n = len(V)
El = sorted(E); ei = {e: i for i, e in enumerate(El)}; mE = len(El)
adj = {v: set() for v in V}
for p, q in E: adj[p].add(q); adj[q].add(p)
flag = {t for t in itertools.combinations(V, 3) if t[1] in adj[t[0]] and t[2] in adj[t[0]] and t[2] in adj[t[1]]}
cand = sorted(flag - T); Tl = sorted(T)

# descriptives
clust = 3*len(flag)/sum(len(adj[v])*(len(adj[v])-1)/2 for v in V)     # global clustering (transitivity)
def rank_gf2(rows):
    piv = {}; r = 0
    for v in rows:
        while v:
            h = v.bit_length() - 1
            if h in piv: v ^= piv[h]
            else: piv[h] = v; r += 1; break
    return r
h1_f2 = mE - (n - 1) - rank_gf2([(1 << ei[(y, z)]) | (1 << ei[(x, z)]) | (1 << ei[(x, y)]) for x, y, z in Tl])

def bd(t):
    x, y, z = t; v = np.zeros(mE); v[ei[(y, z)]] = 1; v[ei[(x, z)]] = -1; v[ei[(x, y)]] = 1; return v
B = lambda ts: np.array([bd(t) for t in ts])
def gap(D):
    ev, evec = sl.eigh(D.T @ D, subset_by_index=[n-1, n-1]); return ev[0], evec[:, 0]
D0 = B(Tl); Cb = B(cand)
rank0 = np.linalg.matrix_rank(D0, tol=1e-8); h1 = mE - n + 1 - rank0
arch = dict(memberships=len(m), base_treaties=m.base_treaty.nunique(), economies=n, links=mE, clustering=clust,
            triangles_of_links=len(flag), checked_triangles=len(T), share_checked=len(T)/len(flag),
            cycle_space_dim=mE - n + 1, uncovered_F2=h1_f2, uncovered_reals=h1, candidates=len(cand))
pd.Series(arch).to_csv(OUT/'architecture_2022.csv', header=['value']); print(pd.Series(arch).round(4).to_string())

# baseline completion
U, S, Vt = np.linalg.svd(D0, full_matrices=False); Q = Vt[S > 1e-8].T
Dcur = D0.copy(); avail = np.ones(len(cand), bool); chosen = []
for step in range(h1):
    res = Cb - (Cb @ Q) @ Q.T; rn = np.linalg.norm(res, axis=1); rn[~avail] = -1; b = int(np.argmax(rn))
    Q = np.hstack([Q, (res[b]/np.linalg.norm(res[b]))[:, None]]); Dcur = np.vstack([Dcur, Cb[b]]); avail[b] = False
    chosen.append(cand[b])
pd.DataFrame(chosen, columns=['a', 'b', 'c']).to_csv(DER/'completion_checks.csv', index=False)
G, w = gap(Dcur); print(f'completion: {h1} checks, gap {G:.4f}')

# targeted design
rows = [dict(additions=0, targeted_gap=G, random_gap=G)]; base = Dcur.copy(); tg = []
for k in range(1, 51):
    s = (Cb @ w)**2; s[~avail] = -1; j = int(np.argmax(s)); avail[j] = False
    Dcur = np.vstack([Dcur, Cb[j]]); G, w = gap(Dcur); tg.append(cand[j])
    if k in (10, 25, 50):
        rg = np.mean([gap(np.vstack([base, Cb[np.random.default_rng(r).choice(len(cand), k, replace=False)]]))[0] for r in range(8)])
        rows.append(dict(additions=k, targeted_gap=G, random_gap=rg)); print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(OUT/'targeted_design.csv', index=False)
pd.DataFrame(tg, columns=['a', 'b', 'c']).to_csv(OUT/'targeted_checks.csv', index=False)
