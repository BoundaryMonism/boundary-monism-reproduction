"""The minimal subject model, discretised: the world the regulator extends (self-record paper, Section 2.1).
World: disturbance d, an OU process dd = -a_C d dt + sqrt(q_C) dW, regime C switching (Markov, rate kc):
  C=0 noisy and slow (q small, sensor noise r large), C=1 clear and fast (q large, r small).
B: strain x relaxing fast to the uncancelled push e = d - r: dx = g (e - x) dt + sqrt(2 T g) dW; B breaks if |x| > L,
  and a broken B is rebuilt at x = 0 at rate rb; while B is broken R has nothing to read and relaxes to zero at rate kr. Label: intact / broken.
R: integral feedback on a noisy reading of B, dr = K (x dt + sqrt(rn_C) dW'), with gain K = Ks[s] set by Sigma.
Sigma: samples a pair of readings at rate gs; disagreement above c raises its level, otherwise it lowers it at weight qd.
I: Sigma's integrity, repaired only while B is intact and near rest.
Continuous parts become a finite chain by the Markov chain approximation (Kushner & Dupuis 2001): on a grid of spacing h,
up/down rates sigma^2/(2h^2) + max(+-mu, 0)/h (locally consistent upwind rates), reflecting at the grid's edge.
Fixed-gain steady-state variance of e (continuous time): V(K) = (q + K^2 r)/(2K); optimal K* = sqrt(q/r), V* = sqrt(q r)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.special import ndtr
BASE=dict(h=0.5,hx=0.25,Md=3.0,L=2.0,g=20.0,T=0.02,rb=1e-4,
          q=[0.005,0.5],a=[0.0025,0.25],rn=[10.0,0.05],kc=0.0005,
          Ks=[0.0224,3.16,3.16],gs=1.0,c=0.5,qd=0.3,delta=0.001,rho=0.05,arest=0.5)
NAMES=['X','D','R','C','S','I']
def grids(P):
    gd=np.arange(-P['Md'],P['Md']+1e-9,P['h']); gx=np.arange(-P['L'],P['L']+1e-9,P['hx'])
    return gd,gx
def sizes_of(P):
    gd,gx=grids(P); return [len(gx)+1,len(gd),len(gd),2,len(P['Ks']),2]
def bd(mu,var,h):
    return var/(2*h*h)+np.maximum(mu,0)/h, var/(2*h*h)+np.maximum(-mu,0)/h
def build(P, mode='track', fix=None, avg=None, nobreak=False):
    gd,gx=grids(P); sizes=sizes_of(P); NX=len(gx); h,hx=P['h'],P['hx']
    G=np.indices(sizes).reshape(6,-1); st=np.array([int(np.prod(sizes[i+1:])) for i in range(6)]); Sn=G.shape[1]; ar=np.arange(Sn)
    broken=(G[0]==NX); x=np.where(broken,0.0,gx[np.minimum(G[0],NX-1)]); d=gd[G[1]]; r=gd[G[2]]; C=G[3]; s=G[4]; I=G[5]
    q=np.array(P['q'])[C]; a=np.array(P['a'])[C]; rn=np.array(P['rn'])[C]; K=np.array(P['Ks'])[s]
    rows=[];cols=[];vals=[]
    def mvto(rate,tgt):
        ok=rate>0; idx=np.nonzero(ok)[0]; rows.append(idx); cols.append(tgt[idx]); vals.append(rate[ok])
    def mv(atom,dd,rate):
        nxt=G[atom]+dd; ok=(nxt>=0)&(nxt<sizes[atom]); mvto(np.where(ok,rate,0.0), ar+dd*st[atom])
    live=~broken
    # B
    ux,dx=bd(P['g']*((d-r)-x),2*P['T']*P['g'],hx); ux=np.where(live,ux,0); dx=np.where(live,dx,0)
    top=(G[0]==NX-1); bot=(G[0]==0)
    mv(0,1,np.where(top,0,ux)); mv(0,-1,np.where(bot,0,dx))
    if not nobreak: mvto(np.where(top,ux,0)+np.where(bot,dx,0), ar+(NX-G[0])*st[0])
    mvto(np.where(broken,P['rb'],0.0), ar+(NX//2-G[0])*st[0])
    # D
    ud,dd_=bd(-a*d,q,h); mv(1,1,ud); mv(1,-1,dd_)
    # R
    ur,dr=bd(K*x,K*K*rn,h); mv(2,1,np.where(live,ur,0)); mv(2,-1,np.where(live,dr,0))
    # with B broken R has nothing to read, and its counter-push relaxes to zero at rate kr
    ui,di=bd(-P.get('kr',1.0)*r,0.0,h); mv(2,1,np.where(broken,ui,0)); mv(2,-1,np.where(broken,di,0))
    # C
    mv(3,1,np.where(C==0,P['kc'],0.0)); mv(3,-1,np.where(C==1,P['kc'],0.0))
    pdis=2*ndtr(-P['c']/np.sqrt(2*rn)); on=(I==1).astype(float)
    if mode in ('track','extrepair','replaced'):
        pu=pdis if mode!='replaced' else avg[s,I]
        mv(4,1,on*P['gs']*pu); mv(4,-1,on*P['qd']*P['gs']*(1-pu))
        rest=(live&(np.abs(x)<=P['arest'])).astype(float)
        mv(5,-1,np.where(I==1,P['delta'],0.0)); mv(5,1,np.where(I==0,P['rho']*(1.0 if mode=='extrepair' else rest),0.0))
    elif mode=='oracle':
        tg=np.where(C==0,fix[0],fix[1]); mv(4,1,np.where(s<tg,50.0,0.0)); mv(4,-1,np.where(s>tg,50.0,0.0))
    Q=sp.csr_matrix((np.concatenate(vals),(np.concatenate(rows),np.concatenate(cols))),shape=(Sn,Sn)); Q.sum_duplicates()
    Q=Q-sp.diags(Q.diagonal())
    keep=np.ones(Sn,bool)
    if mode in ('fixed','oracle'): keep=(I==1)
    if mode=='fixed': keep&=(s==fix)
    idx=np.nonzero(keep)[0]; Q=Q[idx][:,idx]; Q=Q-sp.diags(np.asarray(Q.sum(1)).ravel())
    return Q.tocsc(), G[:,idx], dict(pdis=pdis[idx],e=(d-r)[idx],x=x[idx])
def label(P,G): return (G[0]==sizes_of(P)[0]-1).astype(int)
def stationary(Q):
    S=Q.shape[0]; A=Q.T.tolil(); A[0,:]=1; b=np.zeros(S); b[0]=1
    pi=sla.splu(A.tocsc(),permc_spec='MMD_AT_PLUS_A').solve(b); pi=np.maximum(pi,0); pi/=pi.sum()
    res=float(np.abs(Q.T@pi).sum())
    if res>1e-8: raise RuntimeError(f'stationary residual {res:.2e}')
    return pi
def keep_intact(Q,pi,lab,ts,mask=None):
    A=Q.T.tocsc(); m0=(lab==0) if mask is None else (lab==0)&mask
    p=np.where(m0,pi,0); p/=p.sum(); t0=0; row=[]
    for t in ts: p=sla.expm_multiply(A*(t-t0),p); t0=t; row.append(p[lab==0].sum())
    return np.array(row)
def D(k): return -np.log(np.maximum(1-np.asarray(k),1e-300))
def V(K,q,r): return (q+K*K*r)/(2*K)
