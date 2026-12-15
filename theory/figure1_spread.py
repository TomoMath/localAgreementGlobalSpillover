"""Figure 1 and the related numbers in Appendix C: how the relief from one missing check spreads.

Networks
  (a) Map: hexagonal patch of the triangular lattice with 16 rings (817 countries); every interior country has six partners.
  (b) Seven or more partners: points on hyperbolic circles one unit apart in the Poincare disk, Delaunay-triangulated
      (7 rings, 3,468 countries; interior countries have 7.1 partners on average). Random angular offsets use
      numpy's default_rng(1), so the output is deterministic.
  (c) Share of the total relief on links at each step distance from the three countries (map: 32 rings, 3,169 countries).
Every small triangle is a check except the middle one. Each link is shaded by the unit current from the middle triangle
to the border in the network of checks (largest link = 1, logarithmic colour scale shared by a and b). In a and b each
country sits at a radius equal to its number of steps from the three countries, at its own angle; links up to 4 steps out.

Output: figure1_spread.png, and printed: share of relief on links that touch none of the three countries
(Appendix C: 58 percent on the map, 26 percent with seven or more partners) and the fall of the relief per step
(about 2.7 with seven or more partners).
"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from matplotlib.patches import Polygon
from scipy.spatial import Delaunay
from collections import deque, defaultdict

def face_current(tri, face):
    T = len(tri); edge_tris = defaultdict(list)
    for t, (a, b, c) in enumerate(tri):
        for e in ((a, b), (b, c), (a, c)): edge_tris[tuple(sorted(e))].append(t)
    rows = []; cols = []; vals = []; diag = np.zeros(T)
    for e, ts in edge_tris.items():
        if len(ts) == 2:
            i, j = ts; rows += [i, j]; cols += [j, i]; vals += [-1, -1]; diag[i] += 1; diag[j] += 1
        else: diag[ts[0]] += 1
    L = sp.coo_matrix((vals, (rows, cols)), shape=(T, T)).tocsr() + sp.diags(diag)
    fidx = [t for t in range(T) if sorted(tri[t]) == sorted(face)]; assert len(fidx) == 1
    src = np.zeros(T); src[fidx[0]] = 1.0
    phi = spla.spsolve(L.tocsc(), src)
    return {e: (abs(phi[ts[0]]-phi[ts[1]]) if len(ts) == 2 else abs(phi[ts[0]])) for e, ts in edge_tris.items()}

def plain_lattice(Ls):
    P = []; idx = {}
    for i in range(-Ls, Ls+1):
        for j in range(-Ls, Ls+1):
            if abs(i+j) <= Ls: idx[(i, j)] = len(P); P.append((i+j/2, j*np.sqrt(3)/2))
    P = np.array(P); return P, Delaunay(P).simplices, sorted([idx[(0, 0)], idx[(1, 0)], idx[(0, 1)]])

def hyper(nrings, d=1.0, seed=1):
    rng = np.random.default_rng(seed); P = [(0.0, 0.0)]; r1 = 0.55*d
    for j in range(1, nrings+1):
        r = r1 if j == 1 else r1 + (j-1)*d
        n = 3 if j == 1 else int(round(2*np.pi*np.sinh(r)/d))
        off = rng.uniform(0, 2*np.pi); rad = np.tanh(r/2)
        for m in range(n):
            a = off + 2*np.pi*m/n; P.append((rad*np.cos(a), rad*np.sin(a)))
    return np.array(P)

def plain_hyper(n):
    P = hyper(n)[1:]; return P, Delaunay(P).simplices, [0, 1, 2]

def step_dist(u, mem):
    adj = defaultdict(set)
    for a, b in u: adj[a].add(b); adj[b].add(a)
    dist = {v: 0 for v in mem}; q = deque(mem)
    while q:
        v = q.popleft()
        for w in adj[v]:
            if w not in dist: dist[w] = dist[v]+1; q.append(w)
    return dist

def ring_relief(u, mem):
    dist = step_dist(u, mem); out = defaultdict(float)
    for (a, b), v in u.items(): out[min(dist.get(a, 99), dist.get(b, 99))] += v*v
    tot = sum(out.values()); ks = sorted(out)
    return np.array(ks), np.array([out[k]/tot for k in ks])

def outside_share(u, mem):
    tot = sum(v*v for v in u.values())
    return sum(v*v for e, v in u.items() if e[0] not in mem and e[1] not in mem)/tot

def layout(P, mem, dist):
    ctr = P[mem].mean(0); Q = np.zeros_like(P)
    for v, d in dist.items():
        a = np.arctan2(*(P[v]-ctr)[::-1]); r = 0.55 if d == 0 else d
        Q[v] = (r*np.cos(a), r*np.sin(a))
    return Q

if __name__ == "__main__":
    PM, triM, mM = plain_lattice(16); uM = face_current(triM, mM)
    PS, triS, mS = plain_hyper(7); uS = face_current(triS, mS)
    PL, triL, mL = plain_lattice(32); uL = face_current(triL, mL)
    dM = step_dist(uM, mM); dS = step_dist(uS, mS)
    degS = defaultdict(int)
    for a, b in uS: degS[a] += 1; degS[b] += 1
    kL, rL = ring_relief(uL, mL); kH, rH = ring_relief(uS, mS)
    print("countries: map", len(PM), "| seven or more", len(PS), "| map, panel c", len(PL))
    print("mean partners within 4 steps (seven or more): %.2f" % np.mean([degS[v] for v, d in dS.items() if 1 <= d <= 4]))
    print("relief on links touching none of the three: map %.2f, seven or more %.2f"
          % (outside_share(uM, set(mM)), outside_share(uS, set(mS))))
    print("relief per step, seven or more:", np.round(rH, 4), "ratios", np.round(rH[1:]/rH[:-1], 2))

    K = 4; QM = layout(PM, mM, dM); QS = layout(PS, mS, dS)
    win = lambda u, d: {e: v for e, v in u.items() if d.get(e[0], 99) <= K and d.get(e[1], 99) <= K}
    wM = win(uM, dM); wS = win(uS, dS)
    mx = max(max(wM.values()), max(wS.values()))
    wM = {e: v/mx for e, v in wM.items()}; wS = {e: v/mx for e, v in wS.items()}
    cmap = LinearSegmentedColormap.from_list("blue_red", ["#9ecae1", "#4a90c8", "#7b4fa0", "#c43c39", "#7f0a14"])
    norm = LogNorm(vmin=1e-3, vmax=1); grey = "#5b5b5b"; hi = "#d95f02"; Kc = 11
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 8, "xtick.labelsize": 7.6,
                         "ytick.labelsize": 7.6, "axes.spines.top": False, "axes.spines.right": False})
    fig = plt.figure(figsize=(6.0, 2.6))
    axA = fig.add_axes([0.00, 0.17, 0.30, 0.71]); axB = fig.add_axes([0.31, 0.17, 0.30, 0.71])
    axC = fig.add_axes([0.75, 0.20, 0.24, 0.66])
    for ax, Q, u, mem, title, letter in ((axA, QM, wM, mM, "Map", "a"), (axB, QS, wS, mS, "Seven or more partners", "b")):
        for r in range(1, K+1): ax.add_patch(plt.Circle((0, 0), r, fill=False, color="#d0d0d0", lw=0.6, zorder=0))
        ax.add_patch(Polygon(Q[mem], closed=True, facecolor="#e6e6e6", edgecolor="none", zorder=1))
        es = sorted(u, key=lambda e: u[e])
        ax.add_collection(LineCollection([[Q[a], Q[b]] for a, b in es],
                                         colors=[cmap(norm(max(u[e], 1e-3))) for e in es],
                                         linewidths=[0.3+1.2*norm(max(u[e], 1e-3)) for e in es], zorder=2))
        ax.plot(*Q[mem].T, "o", color="black", ms=2.4, zorder=5)
        ax.set_xlim(-K-0.3, K+0.3); ax.set_ylim(-K-0.3, K+0.3); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(title, loc="center"); ax.text(0.0, 1.02, letter, transform=ax.transAxes, fontweight="bold")
    cax = fig.add_axes([0.08, 0.08, 0.45, 0.03])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal")
    cb.set_label("share of the inconsistency on the link (largest = 1)", labelpad=1)
    axC.plot(kL[:Kc], rL[:Kc], "o-", color=grey, ms=3.0, lw=1.2)
    axC.plot(kH, rH, "o-", color=hi, ms=3.0, lw=1.2)
    axC.set_yscale("log"); axC.set_xlabel("steps from the three countries"); axC.set_ylabel("share of relief")
    axC.text(kL[Kc-1], rL[Kc-1]*1.8, "map", color=grey, ha="right")
    axC.text(kH[-2]+0.3, rH[-2], "seven or more", color=hi, ha="left", va="center")
    axC.set_xticks([0, 2, 4, 6, 8, 10]); axC.margins(0.06); axC.set_title("Relief by distance", loc="center")
    axC.text(-0.45, 1.02, "c", transform=axC.transAxes, fontweight="bold")
    fig.savefig("figure1_spread.png", dpi=400, bbox_inches="tight")
