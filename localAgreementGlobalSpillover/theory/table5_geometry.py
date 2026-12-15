"""Table 5 (Appendix C): value and share of a missing check on flat and curved maps.

In every architecture a country with three partners is placed at the centre; the triangle of its partners is the
candidate (F = q = 3). All quantities follow from Proposition 1 by sparse factorization of the network of checks.

Architectures
  * flat, lattice L: hexagonal patch of the triangular lattice of side L.
  * flat, random, radius R: Delaunay map of grid points in a disk of radius R, each moved uniformly by up to 0.35.
  * hyperbolic, radius R: Delaunay map of points spaced 0.9 apart on hyperbolic circles in the Poincare disk.
  * seven partners, k layers: the layered {3,7} tiling (every interior country other than the centre has 7 partners).
The random and hyperbolic maps use numpy's default_rng(1), drawn in the order below, so the output is deterministic.

Output: table5_geometry.csv (all architectures, including sizes not shown in the paper's table).
Run time: about half a minute.
"""
import numpy as np, pandas as pd
from collections import defaultdict, deque
from scipy.spatial import Delaunay
import scipy.sparse.linalg as spl
from maps import build, orient, analyse, insert_center, tri_lattice

def nw_bound(faces, f):
    """Nash-Williams lower bound on the resistance and the depth (steps from the candidate to the border)."""
    fe = defaultdict(list)
    for j, fc in enumerate(faces):
        for (x, y) in [(fc[0], fc[1]), (fc[1], fc[2]), (fc[2], fc[0])]: fe[(min(x, y), max(x, y))].append(j)
    adj = defaultdict(list); bnd = set()
    for k, js in fe.items():
        if len(js) == 2: adj[js[0]].append(js[1]); adj[js[1]].append(js[0])
        else: bnd.add(js[0])
    supp = [j for j in range(len(faces)) if abs(f[j]) > 1e-9]
    dist = {j: 0 for j in supp}; dq = deque(supp)
    while dq:
        x = dq.popleft()
        for y in adj[x]:
            if y not in dist: dist[y] = dist[x] + 1; dq.append(y)
    depth = min(dist[j] for j in bnd)
    cut = defaultdict(int)
    for k, js in fe.items():
        if len(js) == 2:
            d0, d1 = dist[js[0]], dist[js[1]]
            if d0 != d1 and min(d0, d1) < depth: cut[min(d0, d1)] += 1
    return sum(1 / v for v in cut.values()), depth

def run(faces, pts, tau, label):
    r = analyse(faces, len(pts), tau)
    E, d2 = build(faces); lu = spl.splu((d2.T @ d2).tocsc())
    a, b, c = tau; bvec = np.zeros(len(E))
    for (x, y) in [(a, b), (b, c), (c, a)]: bvec[E[(min(x, y), max(x, y))]] += (1 if x < y else -1)
    NW, depth = nw_bound(faces, lu.solve(d2.T @ bvec))
    r.update(NWlb=r['sigma']**2 * NW, depth=depth, label=label)
    return r

def orient_comb(faces):
    """Orient the faces of a disk coherently by breadth-first search over shared links."""
    faces = [list(f) for f in faces]; ef = defaultdict(list)
    for j, f in enumerate(faces):
        for k in range(3): ef[frozenset((f[k], f[(k+1) % 3]))].append(j)
    seen = [False]*len(faces); seen[0] = True; dq = deque([0])
    directed = lambda f: {(f[k], f[(k+1) % 3]) for k in range(3)}
    while dq:
        j = dq.popleft(); dj = directed(faces[j])
        for k in range(3):
            for i in ef[frozenset((faces[j][k], faces[j][(k+1) % 3]))]:
                if not seen[i]:
                    if directed(faces[i]) & dj: faces[i] = faces[i][::-1]
                    seen[i] = True; dq.append(i)
    return [tuple(f) for f in faces]

def tiling37(layers):
    """Layered {3,7} tiling around a country with seven partners."""
    deg = defaultdict(int); faces = []; nv = 8; bd = list(range(1, 8))
    for i in range(7): faces.append((0, bd[i], bd[(i+1) % 7]))
    for v in range(1, 8): deg[v] = 3
    deg[0] = 7
    for _ in range(layers):
        m = len(bd); s = list(range(nv, nv+m)); nv += m; newbd = []
        for i in range(m):
            v = bd[i]; faces.append((bd[i], bd[(i+1) % m], s[i]))
            extras = 7 - deg[v] - 2
            chain = [s[i-1]] + [nv+k for k in range(extras)] + [s[i]]; nv += extras
            for k in range(len(chain)-1): faces.append((v, chain[k], chain[k+1]))
            newbd += chain[:-1]
        bd = newbd; deg = defaultdict(int)
        for f in faces:
            for x in f: deg[x] += 1
        deg = {x: (d+1 if x in set(bd) else d) for x, d in deg.items()}
    return faces, nv

if __name__ == "__main__":
    rows = []
    for L in [4, 8, 16, 32, 64, 128]:
        pts, faces = tri_lattice(L); pts, faces, tau = insert_center(pts, faces)
        rows.append(run(faces, pts, tau, f'flat, lattice L={L}'))
    rng = np.random.default_rng(1)
    for Rr in [8, 16, 32, 64, 128]:
        g = np.mgrid[-Rr:Rr+1, -Rr:Rr+1].reshape(2, -1).T.astype(float)
        g = g[(g**2).sum(1) <= Rr**2]; g = g + rng.uniform(-0.35, 0.35, g.shape)
        faces = orient([tuple(t) for t in Delaunay(g).simplices], g)
        pts, faces, tau = insert_center(g, faces); rows.append(run(faces, pts, tau, f'flat, random, radius {Rr}'))
    def hyp_disk(Rh, h=0.9):
        P = [(0.0, 0.0)]; k = 1
        while k*h <= Rh:
            r = k*h; m = int(np.floor(2*np.pi*np.sinh(r)/h)); e = np.tanh(r/2); off = rng.uniform(0, 2*np.pi)
            th = off + 2*np.pi*np.arange(m)/m; P += list(zip(e*np.cos(th), e*np.sin(th))); k += 1
        return np.array(P)
    for Rh in [2.7, 3.6, 4.5, 5.4, 6.3, 7.2]:
        g = hyp_disk(Rh); faces = orient([tuple(t) for t in Delaunay(g).simplices], g)
        pts, faces, tau = insert_center(g, faces); rows.append(run(faces, pts, tau, f'hyperbolic, radius {Rh}'))
    for layers in [2, 3, 4, 5, 6]:
        faces, nv = tiling37(layers); faces = orient_comb(faces)
        a, b, c = faces[0]; v = nv
        faces2 = orient_comb(faces[1:] + [(a, b, v), (b, c, v), (c, a, v)])
        E, d2 = build(faces2); lu = spl.splu((d2.T @ d2).tocsc())
        r = analyse(faces2, nv+1, (a, b, c)); r.update(label=f'seven partners, {layers} layers'); rows.append(r)
    df = pd.DataFrame(rows)
    cols = ['label', 'V', 'depth', 'Delta', 'q', 'F', 'R', 'S', 'memgain', 's', 'Gamma', 'Gq3']
    df[cols].rename(columns={'V': 'countries'}).to_csv('table5_geometry.csv', index=False)
    pd.set_option('display.width', 200); print(df[cols].round(3).to_string())
