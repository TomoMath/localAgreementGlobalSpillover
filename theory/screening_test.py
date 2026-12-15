"""Screening test of Section 6 ("Beyond maps"): locally redundant checks only screen a candidate.

Construction (all choices fixed here, so that the test is reproducible):
  * Base map: the hexagonal patch of the triangular lattice with radius L (3L(L+1)+1 countries).
  * Candidate: the central face ABC. A country is inserted at its centre, and another at the centre of each of
    the three resulting faces, so that ABC encloses F = 9 checks. ABC itself is the candidate (no check), and
    its three sub-triangles, each enclosing 3 checks, are added as locally redundant checks (the three
    redundant checks that overlap the candidate).
  * Background: every other face of the base lattice receives a country at its centre (p = 1; the function also
    accepts 0 <= p < 1, choosing faces independently with probability p), and the original face is kept as a
    locally redundant check enclosing the 3 new faces. The test reported in the paper uses p = 1, so it involves
    no randomness.
  * The map X0 consists of all faces of the final triangulation; the redundant checks Y are the triangles above.

Computation (Proposition "Locally redundant checks" in Appendix A):
  M = I + sum_y g_y g_y^T on the faces of X0, with g_y the indicator of the faces that y encloses;
  f = indicator of the 9 faces enclosed by ABC; screened pattern f~ = M^{-1} f, screened charge F~ = 1'f~;
  q = f'f~; u is the current of sources f~ in the network of checks of X0 (faces joined across shared links,
  border links to ground): G phi = f~, u_e = phi difference across e (phi itself on a border link);
  R = |u|^2, S = 2R/(1+q), members' gain = sum_e nu_e u_e^2/(1+q), s = members' gain / S.
For small L the script also builds H = sum over all checks b b^T on the links and checks H u = b directly.
"""
import sys, csv
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
from scipy.spatial import Delaunay
from collections import defaultdict

def hex_lattice(L):
    pts=[]; idx={}
    for i in range(-L,L+1):
        for j in range(-L,L+1):
            if abs(i+j)<=L: idx[(i,j)]=len(pts); pts.append((i+j/2,j*np.sqrt(3)/2))
    pts=np.array(pts); faces=[tuple(sorted(t)) for t in Delaunay(pts).simplices]
    return pts, faces, tuple(sorted([idx[(0,0)],idx[(1,0)],idx[(0,1)]]))

def insert(face, nv):
    a,b,c=face; x=nv
    return [tuple(sorted(t)) for t in ((a,b,x),(b,c,x),(a,c,x))], nv+1

def build(L, p, seed):
    rng=np.random.default_rng(seed)
    pts,base,cand=hex_lattice(L); nv=len(pts)
    faces=[]; Y=[]                                   # Y: list of (redundant triangle, list of faces it encloses)
    for t in base:
        if t==cand:
            subs,nv=insert(t,nv)
            inner=[]
            for s in subs:
                ss,nv=insert(s,nv); inner+=ss; Y.append((s,ss))
            faces+=inner; cand_faces=list(inner)
        elif rng.random()<p:
            ss,nv=insert(t,nv); faces+=ss; Y.append((t,ss))
        else:
            faces.append(t)
    return faces, Y, cand, cand_faces, nv

def solve(L, p, seed=0, check_H=False):
    faces,Y,cand,cand_faces,nv=build(L,p,seed)
    T=len(faces); fid={f:i for i,f in enumerate(faces)}
    edge_faces=defaultdict(list)
    for i,(a,b,c) in enumerate(faces):
        for e in ((a,b),(b,c),(a,c)): edge_faces[e].append(i)
    # grounded Laplacian of the network of checks of X0
    rows=[];cols=[];vals=[];diag=np.zeros(T)
    for e,fs in edge_faces.items():
        if len(fs)==2:
            i,j=fs; rows+=[i,j]; cols+=[j,i]; vals+=[-1.,-1.]; diag[i]+=1; diag[j]+=1
        else: diag[fs[0]]+=1
    G=(sp.coo_matrix((vals,(rows,cols)),shape=(T,T))+sp.diags(diag)).tocsc()
    # M = I + sum g g^T
    gr=[];gc=[]
    for k,(y,ss) in enumerate(Y):
        for s in ss: gr.append(fid[s]); gc.append(k)
    Gy=sp.coo_matrix((np.ones(len(gr)),(gr,gc)),shape=(T,len(Y))).tocsr()
    M=(sp.identity(T)+Gy@Gy.T).tocsc()
    f=np.zeros(T); f[[fid[s] for s in cand_faces]]=1.0
    ft=spla.spsolve(M,f); q=f@ft; Ft=ft.sum()
    phi=spla.spsolve(G,ft)
    u={}
    # orientation-free magnitudes suffice for |u|^2 and the members' gain
    for e,fs in edge_faces.items():
        u[e]=(phi[fs[0]]-phi[fs[1]]) if len(fs)==2 else phi[fs[0]]
    R=sum(v*v for v in u.values()); S=2*R/(1+q)
    mem=set(cand)
    memgain=sum((int(e[0] in mem)+int(e[1] in mem))*v*v for e,v in u.items())/(1+q)
    out=dict(L=L,p=p,seed=seed,countries=nv,checks=T,redundant=len(Y),overlapping=3,F=len(cand_faces),
             screened_charge=Ft,q=q,R=R,S=S,members_gain=memgain,share=memgain/S)
    if check_H:
        out['Hu_minus_b']=direct_check(faces,Y,cand,u,edge_faces)
    return out

def direct_check(faces,Y,cand,u_mag,edge_faces):
    """Build H on the links with consistent orientations and verify H u = b for the candidate."""
    E=sorted(edge_faces); eid={e:i for i,e in enumerate(E)}
    def bvec(tri):                      # boundary a->b->c->a with links oriented low->high
        a,b,c=tri; v=np.zeros(len(E))
        for x,y in ((a,b),(b,c),(c,a)):
            v[eid[(min(x,y),max(x,y))]]+= 1.0 if x<y else -1.0
        return v
    checks=[bvec(t) for t in faces]+[bvec(y) for y,_ in Y]
    B=np.array(checks); H=B.T@B; b=bvec(cand)
    u=np.linalg.lstsq(H,b,rcond=None)[0]
    return float(np.abs(H@u-b).max())

if __name__=="__main__":
    rows=[solve(8,0.0,check_H=True)]
    for L in (8,16,32,64):
        rows.append(solve(L,1.0))
    keys=list(rows[0].keys())
    for r in rows: r.setdefault('Hu_minus_b','')
    with open("screening_test.csv","w",newline="") as fh:
        w=csv.DictWriter(fh,fieldnames=keys); w.writeheader(); [w.writerow(r) for r in rows]
    for r in rows: print({k:(round(float(v),4) if isinstance(v,(float,np.floating)) else v) for k,v in r.items()})
