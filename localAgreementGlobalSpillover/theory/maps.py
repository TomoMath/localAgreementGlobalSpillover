
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from collections import defaultdict, deque

def build(faces):
    E={}; rows=[];cols=[];vals=[]
    def eid(a,b):
        k=(min(a,b),max(a,b))
        if k not in E: E[k]=len(E)
        return E[k], (1 if a<b else -1)
    for j,(a,b,c) in enumerate(faces):
        for (x,y) in [(a,b),(b,c),(c,a)]:
            i,s=eid(x,y); rows.append(i);cols.append(j);vals.append(s)
    return E, sp.csr_matrix((vals,(rows,cols)),shape=(len(E),len(faces)))

def orient(faces,pts):
    out=[]
    for a,b,c in faces:
        cr=(pts[b][0]-pts[a][0])*(pts[c][1]-pts[a][1])-(pts[b][1]-pts[a][1])*(pts[c][0]-pts[a][0])
        out.append((a,b,c) if cr>0 else (a,c,b))
    return out

def analyse(faces,nv,tau):
    E,d2=build(faces)
    G=(d2.T@d2).tocsc(); lu=spl.splu(G)
    a,b,c=tau; bvec=np.zeros(len(E))
    for (x,y) in [(a,b),(b,c),(c,a)]:
        bvec[E[(min(x,y),max(x,y))]] += (1 if x<y else -1)
    f=lu.solve(d2.T@bvec); resid=np.linalg.norm(d2@f-bvec)
    phi=lu.solve(f); u=d2@phi
    q=bvec@u; F=np.abs(f).sum(); sigma=f.sum()
    deg=defaultdict(int); inc=defaultdict(list)
    for (x,y),i in E.items(): deg[x]+=1; deg[y]+=1; inc[x].append(i); inc[y].append(i)
    Delta=max(deg.values())
    memg=sum(u[i]**2 for v in tau for i in inc[v])/(1+q)
    R=u@u; S=2*R/(1+q); s=memg/S
    fe=defaultdict(list)
    for j,fc in enumerate(faces):
        for (x,y) in [(fc[0],fc[1]),(fc[1],fc[2]),(fc[2],fc[0])]: fe[(min(x,y),max(x,y))].append(j)
    adj=defaultdict(list); bnd=set()
    for k,js in fe.items():
        if len(js)==2: adj[js[0]].append(js[1]); adj[js[1]].append(js[0])
        else: bnd.add(js[0])
    supp=[j for j in range(len(faces)) if abs(f[j])>1e-9]
    dist={j:0 for j in supp}; dq=deque(supp)
    while dq:
        x=dq.popleft()
        for y in adj[x]:
            if y not in dist: dist[y]=dist[x]+1; dq.append(y)
    cut=defaultdict(int)
    for k,js in fe.items():
        if len(js)==2:
            d0,d1=dist[js[0]],dist[js[1]]
            if d0!=d1: cut[min(d0,d1)]+=1
        else: cut[dist[js[0]]]+=1
    NW=sum(1/v for v in cut.values())
    lam=spl.eigsh(G,k=1,sigma=-1e-3,which='LM',v0=np.ones(G.shape[0]),return_eigenvectors=False)[0]
    return dict(V=nv,nF=len(faces),depth=min(dist[j] for j in bnd),Delta=Delta,resid=resid,q=q,F=F,sigma=sigma,
                maxu=np.abs(u).max(),R=R,NWlb=sigma**2*NW,S=S,memgain=memg,s=s,
                s_bound=3*Delta*F**2/(2*R),s_NW=3*Delta*F**2/(2*sigma**2*NW),Gamma=lam,Gq3=lam*q/3)

def insert_center(pts,faces):
    pts=np.array(pts); cen=pts.mean(0)
    cents=np.array([pts[list(f)].mean(0) for f in faces])
    j=np.argmin(((cents-cen)**2).sum(1)); a,b,c=faces[j]
    v=len(pts); pts=np.vstack([pts,cents[j]])
    nf=[f for i,f in enumerate(faces) if i!=j]+[(a,b,v),(b,c,v),(c,a,v)]
    return pts,orient(nf,pts),(a,b,c)

def tri_lattice(L):
    idx={};pts=[]
    for i in range(-L,L+1):
        for j in range(-L,L+1):
            if abs(i+j)<=L:
                idx[(i,j)]=len(pts); pts.append((i+0.5*j, j*np.sqrt(3)/2))
    faces=[]
    for (i,j),v in idx.items():
        for t in [((i+1,j),(i,j+1)),((i+1,j),(i+1,j-1))]:
            if t[0] in idx and t[1] in idx: faces.append((v,idx[t[0]],idx[t[1]]))
    pts=np.array(pts); return pts,orient(faces,pts)
