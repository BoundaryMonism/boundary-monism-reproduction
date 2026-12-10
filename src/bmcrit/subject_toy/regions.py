"""Region helpers for the minimal subject model (model.py): part and atom tables, the index of each state's values on
a set of atoms, the averaged laws (a set of moves averaged over other atoms' values with given weights), closures,
and the projected chain's label window. Parts: B = [X], R = [R], Sg = [S], I = [I], D = [D], C = [C]; label: B intact
(0) or broken (1)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, itertools, json, sys, time
from .model import build, stationary, label, sizes_of, BASE, D
ATOMS=['X','D','R','C','S','I']
PARTS={'B':['X'],'R':['R'],'Sg':['S'],'I':['I'],'D':['D'],'C':['C']}
# label -> (the part that carries it, the label on full states). broken: B intact (0) or broken (1). cautious: Sigma at a
# cautious level (s >= 1, low gain) or not; it follows the world regime, so it asks whether Sigma holds a thing of its own
# at the regime's level.
LABELS={'broken':('B',lambda P,G: label(P,G)),'cautious':('Sg',lambda P,G:(G[4]>=1).astype(int))}
def coords(P,G): return {a:G[i] for i,a in enumerate(ATOMS)}
def sub_index(P,G,atoms):
    sz=sizes_of(P); idx=np.zeros(G.shape[1],np.int64); n=1
    for i,a in enumerate(ATOMS):
        if a in atoms: idx=idx*sz[i]+G[i]; n*=sz[i]
    u,inv=np.unique(idx,return_inverse=True); return inv, len(u)
def offdiag(Q):
    c=sp.coo_matrix(Q); k=(c.row!=c.col)&(c.data!=0); return c.row[k],c.col[k],c.data[k]
def assemble(N,r,c,v):
    M=sp.csr_matrix((v,(r,c)),shape=(N,N)); M.sum_duplicates(); M=M-sp.diags(M.diagonal())
    return (M-sp.diags(np.asarray(M.sum(1)).ravel())).tocsc()
def averaged_law(Q,iA,nA,iB,nB,wB,move_mask):
    """Transitions in move_mask change A's coordinates only (B unchanged): replace each rate by its average over B's
    coordinate with weights wB, applied at every B value. Other transitions untouched."""
    r,c,v=offdiag(Q); N=Q.shape[0]
    idx=np.full((nA,nB),-1,np.int64); idx[iA,iB]=np.arange(N)
    m=move_mask(r,c); keep=~m
    key=iA[r[m]]*nA+iA[c[m]]; uk,inv=np.unique(key,return_inverse=True)
    R=np.bincount(inv,weights=v[m]*wB[iB[r[m]]],minlength=len(uk))
    ar,ac=uk//nA,uk%nA
    src=idx[ar,:].ravel(); dst=idx[ac,:].ravel(); val=np.repeat(R,nB)
    return assemble(N,np.concatenate([r[keep],src]),np.concatenate([c[keep],dst]),np.concatenate([v[keep],val]))
def closure(Q,lab,starts,ts):
    A=Q.T.tocsc(); out=[]
    for a in (0,1):
        p=starts[a].copy(); t0=0; row=[]
        for t in ts: p=sla.expm_multiply(A*(t-t0),p); t0=t; row.append(p[lab==a].sum())
        out.append(row)
    return [float(x) for x in D(np.min(np.array(out),axis=0))]
def levels_of(Q,pi,iS,nS,lab,k=16):
    """Times of the region's pi-weighted projected chain, slowest first, and each mode's label score: the pi-weighted
    correlation of its (right) eigenfunction with the label indicator."""
    Pi=sp.csr_matrix((np.ones(len(iS)),(np.arange(len(iS)),iS)),shape=(len(iS),nS))
    Qo=Q-sp.diags(Q.diagonal()); Mx=(Pi.T@sp.diags(pi)@Qo@Pi).tocsr(); Mx=Mx-sp.diags(Mx.diagonal())
    piS=np.asarray(Pi.T@pi).ravel(); Mx=sp.diags(1/np.maximum(piS,1e-300))@Mx; Mx=Mx-sp.diags(np.asarray(Mx.sum(1)).ravel())
    if nS<=3000: w,V=np.linalg.eig(Mx.toarray())
    else: w,V=sla.eigs(Mx.tocsc(),k=k,sigma=-1e-9,which='LM')
    o=np.argsort(-w.real); w,V=w[o],V[:,o]
    pw=piS/piS.sum(); l=np.bincount(iS,weights=pi*lab,minlength=nS)/np.maximum(piS,1e-300); l=l-pw@l; ln=np.sqrt(pw@(l*l))
    sc=[]
    for j in range(1,len(w)):
        f=V[:,j]-pw@V[:,j]; sc.append(float(abs(pw@(np.conj(f)*l))/max(np.sqrt(pw@np.abs(f)**2)*ln,1e-300)))
    t=1/np.maximum(-w.real[1:],1e-300); return t,np.array(sc)
def label_window(t,sc,rel=1e-3):
    j=int(np.argmax(sc)); ts_=t[j]; fast=[x for x in t[j+1:] if x<ts_*(1-rel)]
    return j,ts_,(fast[0] if fast else np.nan)
