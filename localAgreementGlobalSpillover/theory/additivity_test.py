"""Additivity test of Section 7 (Theorem 3): disjoint missing checks are worth exactly the sum of their values.

Construction (all choices fixed here, so that the test is reproducible; no randomness):
  * Base map: the hexagonal patch of the triangular lattice with radius L (3L(L+1)+1 countries), every face a check.
  * Three-partner countries: in every upward face with corners (i,j), (i+1,j), (i,j+1) and both i and j even, a country
    is inserted at the centre, joined to the three corners. The face is replaced by the three faces around the new
    country, which are checks; the face itself is the candidate (no check). The candidates are disjoint.
  * Every other face of the base lattice stays a check.

Computation (H = d2 d2^T on the links, G = d2^T d2 on the checks; the map is a disk, so G is invertible):
  for each candidate with boundary b: u = H^{-1} b = d2 G^{-1} G^{-1} d2^T b, q = b'u,
  S = 2|u|^2/(1+q), members' gain = sum_e nu_e u_e^2/(1+q).
  Joint value of building all candidates (Woodbury, with U = [u_k], Q = B'U):  2 tr((I+Q)^{-1} U'U).
  Total exposure before building = sum_i L_i = 2 tr(H^{-1}) = 2 tr(G^{-1}).
  max_offdiag_q = max |b_k' H^{-1} b_l| over k != l.
"""
import csv
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from collections import defaultdict

def build(L):
    idx = {}
    for i in range(-L, L+1):
        for j in range(-L, L+1):
            if abs(i+j) <= L: idx[(i, j)] = len(idx)
    nv = len(idx); n0 = nv; faces = []; cands = []
    for (i, j), v in idx.items():
        up = ((i+1, j), (i, j+1)); dn = ((i+1, j), (i+1, j-1))
        if up[0] in idx and up[1] in idx:
            a, b, c = v, idx[up[0]], idx[up[1]]
            if i % 2 == 0 and j % 2 == 0:
                x = nv; nv += 1
                faces += [(a, b, x), (b, c, x), (c, a, x)]; cands.append((a, b, c))
            else:
                faces.append((a, b, c))
        if dn[0] in idx and dn[1] in idx:
            faces.append((v, idx[dn[0]], idx[dn[1]]))
    return n0, nv, faces, cands

def run(L):
    n0, nv, faces, cands = build(L)
    E = {}
    def eid(a, b):
        k = (min(a, b), max(a, b))
        if k not in E: E[k] = len(E)
        return E[k], (1.0 if a < b else -1.0)
    r, c, v = [], [], []
    for j, (a, b, x) in enumerate(faces):
        for (p, q) in ((a, b), (b, x), (x, a)):
            i, s = eid(p, q); r.append(i); c.append(j); v.append(s)
    d2 = sp.csr_matrix((v, (r, c)), shape=(len(E), len(faces)))
    B = np.zeros((len(E), len(cands)))
    for k, (a, b, x) in enumerate(cands):
        for (p, q) in ((a, b), (b, x), (x, a)):
            i, s = eid(p, q); B[i, k] += s
    G = (d2.T @ d2).toarray(); Ginv = np.linalg.inv(G)
    U = d2 @ (Ginv @ (Ginv @ (d2.T @ B)))          # H^{-1} B
    Q = B.T @ U; q = np.diag(Q); UU = U.T @ U
    S = 2*np.diag(UU)/(1+q)
    joint = 2*np.trace(np.linalg.solve(np.eye(len(cands))+Q, UU))
    total = 2*np.trace(Ginv)
    inc = defaultdict(list)
    for (p, qq), i in E.items(): inc[p].append(i); inc[qq].append(i)
    memg = np.array([sum(U[i, k]**2 for w in cands[k] for i in inc[w]) for k in range(len(cands))])/(1+q)
    off = np.abs(Q - np.diag(q)).max()
    resid = np.abs(d2 @ (d2.T @ U) - B).max()       # H U = B
    return dict(L=L, countries=nv, three_partner=nv-n0, share_three_partner=(nv-n0)/nv, candidates=len(cands),
                max_offdiag_q=off, HU_minus_B=resid, sum_S=S.sum(), joint_S=joint, total_exposure=total,
                share_of_exposure=joint/total, memgain_max=memg.max(), S_median=np.median(S), S_max=S.max())

if __name__ == "__main__":
    rows = [run(L) for L in (6, 10, 14, 18)]
    with open("additivity_test.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); [w.writerow(x) for x in rows]
    for x in rows: print({k: (round(float(val), 4) if isinstance(val, float) else val) for k, val in x.items()})
