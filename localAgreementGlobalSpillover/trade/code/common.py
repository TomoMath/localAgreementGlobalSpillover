"""Shared functions for the trade-agreement illustration (Section 9, Appendices D and E).
All paths are relative to the trade/ folder."""
import itertools, pathlib
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parent.parent
RAW, INP, DER, OUT = ROOT/'data/raw', ROOT/'data/inputs', ROOT/'data/derived', ROOT/'output'
OUT.mkdir(exist_ok=True); DER.mkdir(exist_ok=True)
YEARS = [2000, 2005, 2010, 2015]

def membership():
    return pd.read_csv(DER/'treaty_membership.csv')

def active(m, year):
    return m[(m.first_year_in_force <= year) & (m.exit_year > year)]

def complex_of(m, year):
    """Links (pairs) and checks (triples) of the agreements in force in `year`."""
    E, T = set(), set()
    for _, g in active(m, year).groupby('base_treaty'):
        c = sorted(set(g.iso3))
        E |= set(itertools.combinations(c, 2)); T |= set(itertools.combinations(c, 3))
    return E, T

def completion():
    """The 76 checks of the baseline completion (02_architecture_2022.py), as sorted triples."""
    return [tuple(sorted(r)) for r in pd.read_csv(DER/'completion_checks.csv')[['a', 'b', 'c']].values]

def regions():
    r = pd.read_csv(INP/'regions5.csv'); return dict(zip(r.iso3, r.region))

class Architecture:
    """Links, checks and candidates of one year, with H restricted to the space of inconsistencies C.
    Links (x, y) with x < y are oriented from x to y; the boundary of (x, y, z) is e_xy + e_yz - e_xz.
    Q is an orthonormal basis of C (the orthogonal complement of the consistent terms)."""
    def __init__(self, m, year):
        self.E, self.T = complex_of(m, year)
        self.El = sorted(self.E); self.ei = {e: i for i, e in enumerate(self.El)}; self.nE = len(self.El)
        self.nodes = sorted({x for e in self.El for x in e}); self.ni = {v: i for i, v in enumerate(self.nodes)}
        self.adj = {v: set() for v in self.nodes}
        for x, z in self.El: self.adj[x].add(z); self.adj[z].add(x)
        tri = {tuple(sorted((x, z, w))) for x, z in self.El for w in self.adj[x] & self.adj[z]}
        self.triangles = tri; self.cand = sorted(tri - self.T)
        D = np.zeros((self.nE, len(self.nodes)))
        for (x, z), i in self.ei.items(): D[i, self.ni[x]] = -1; D[i, self.ni[z]] = 1
        self.D = D
        U, sv, _ = np.linalg.svd(D, full_matrices=True); self.Q = U[:, (sv > 1e-9).sum():]
        BT = np.array([self.bvec(t) for t in sorted(self.T)])
        self.H0 = self.Q.T @ (BT.T @ BT) @ self.Q
        self.Cb = np.array([self.Q.T @ self.bvec(t) for t in self.cand])
        self.nu = np.zeros((len(self.cand), self.nE))           # nu_e: number of the candidate's members on link e
        for k, t in enumerate(self.cand):
            for (x, z), i in self.ei.items(): self.nu[k, i] = (x in t) + (z in t)

    def bvec(self, t):
        x, y, z = t; v = np.zeros(self.nE)
        v[self.ei[(x, y)]] = 1; v[self.ei[(y, z)]] = 1; v[self.ei[(x, z)]] = -1; return v

    def complete(self, mode, seed=0, given=None, tol=1e-6):
        """Indices of the candidates added to make the architecture coherent.
        mode 'given': the triples in `given`; 'greedy': repeatedly the candidate with the largest component in the uncovered
        directions; 'random': candidates in a random order (numpy default_rng(seed)), skipping those adding nothing."""
        if mode == 'given': return {i for i, t in enumerate(self.cand) if t in set(given)}
        w, V = np.linalg.eigh(self.H0); N = V[:, w < 1e-8]; added = set()
        order = list(range(len(self.cand))); np.random.default_rng(seed).shuffle(order)
        while N.shape[1] > 0:
            proj = self.Cb @ N; nr = np.linalg.norm(proj, axis=1); nr[list(added)] = 0
            if nr.max() < tol: break
            k = int(np.argmax(nr)) if mode == 'greedy' else next(i for i in order if nr[i] > tol)
            added.add(k); p = proj[k]/np.linalg.norm(proj[k])
            W_, s_, _ = np.linalg.svd(N @ (np.eye(N.shape[1]) - np.outer(p, p)), full_matrices=False); N = W_[:, s_ > tol]
        return added

    def values(self, added, eps=0.0):
        """S, members' gain, s and q (Proposition 1) for every candidate not in `added`; also the gap."""
        H = self.H0.copy()
        if added:
            A = np.array(sorted(added)); H = H + self.Cb[A].T @ self.Cb[A]
        if eps: H = H + eps*np.eye(H.shape[0])
        w, V = np.linalg.eigh(H)
        # Directions of C that no triangle of links can detect (b'z = 0 for every check and candidate) do not affect any
        # candidate; they are dropped (pseudo-inverse), since inverting their rounding-level eigenvalues only amplifies noise.
        nz = w > 1e-10; self.undetectable = int((~nz).sum())
        w, V = w[nz], V[:, nz]; Hinv = V @ np.diag(1/w) @ V.T
        keep = [i for i in range(len(self.cand)) if i not in added]
        Uc = self.Cb[keep] @ Hinv; q = (Uc*self.Cb[keep]).sum(1); u = Uc @ self.Q.T
        S = 2*(u**2).sum(1)/(1 + q); mg = (self.nu[keep]*u*u).sum(1)/(1 + q)
        first = (self.Cb[keep] @ V[:, 0])**2                     # first-order effect on the weakest direction
        d = pd.DataFrame({'cand': [' '.join(self.cand[i]) for i in keep], 'q': q, 'R': (u**2).sum(1), 'S': S,
                          'memgain': mg, 's': mg/S, 'first_order': first})
        return d, float(w[0]), u, keep

def triadic_ols(y, X, F, M):
    """OLS of y on X after partialling out F (with a constant). Standard errors allow correlation between any two
    candidates that share a member (M: candidates x economies indicator), as in Fafchamps and Gubert (2007)."""
    n = len(y); F = np.column_stack([np.ones(n), F[:, F.std(0) > 0]]) if F.shape[1] else np.ones((n, 1))
    def res(v):
        b, *_ = np.linalg.lstsq(F, v, rcond=None); return v - F @ b
    ry = res(y); RX = np.column_stack([res(X[:, j]) for j in range(X.shape[1])])
    b, *_ = np.linalg.lstsq(RX, ry, rcond=None); e = ry - RX @ b
    Sx = RX*e[:, None]; meat = np.zeros((X.shape[1],)*2)
    for s0 in range(0, n, 1500):
        A = (M[s0:s0+1500] @ M.T > 0).astype(float); meat += Sx[s0:s0+1500].T @ (A @ Sx)
    XtXi = np.linalg.inv(RX.T @ RX); var = np.diag(XtXi @ meat @ XtXi)
    se = np.sqrt(np.where(var > 0, var, np.nan))          # this estimator is not guaranteed positive; NaN if it is not
    return b, se
