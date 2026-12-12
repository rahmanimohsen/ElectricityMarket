"""
adapt2.py - adaptive play on the IEEE 30-bus market with an ADJUSTING regulator (Section VI-E/G, Figs. 6 and 7).

Same firms' moves as adapt.py (Algorithm 1). Every K trial moves the regulator updates its line charges
from the observed flows:
    mode 2  adjusting per-MW price:   tau <- [tau + kap * h(x)]_+         (Proposition 6)
    mode 3  adjusting overload penalty: lambda <- lambda + kap * [h(x)]_+  (only rises)
The price history (one row per update) is stored in 'hist' for Fig. 7(b).
Run:  python adapt2.py <mode> <runs> <trial moves> <kappa> <K> <tag>
      python adapt2.py 2 40 1000000 0.2 500 price      -> ad2_price.npy   (adjusting price, Fig. 6 and 7)
      python adapt2.py 3 40 1000000 0.2 500 penmono    -> ad2_penmono.npy (adjusting penalty, Fig. 6)
      python adapt2.py 2 10 1000000 2.0 500 k500       timescales test: update every 500 moves
      python adapt2.py 2 10 1000000 2.0 1   k1         ... or after every move
"""
import numpy as np, numba as nb, sys, time
# PTDF array and binding lines are shared with adapt.py
from adapt import PT,Bi,sgB
from common import *
@nb.njit(cache=True)
# One run; like adapt.run but with the regulator's updates and a history of prices.
# hist[k] = (prices on the binding lines, largest overload, regulator revenue) at update k.
def run2(seed,T,mode,lv,kap,K,sd,PT,beta,cq,dl,Pmax,firm,rate,Bi,sgB,alpha,hist):
    np.random.seed(seed)
    NG,nJ=PT.shape[1],PT.shape[2]; L=PT.shape[0]; nB=Bi.shape[0]
    s=np.zeros((NG,nJ)); P=np.zeros(NG); Sf=np.zeros((3,nJ)); d=np.zeros(nJ); F=np.zeros(L)
    mu=np.zeros(L); md=np.zeros(L)
    gs=np.zeros((3,3),np.int64); ng=np.zeros(3,np.int64)
    for g in range(NG):
        f=firm[g]; gs[f,ng[f]]=g; ng[f]+=1
    for t in range(T):
        # regulator's turn: record the state, then update the line charges
        if t%K==0:
            hk=t//K
            if hk<hist.shape[0]:
                mo=-1e9; rev=0.0
                for l in range(L):
                    ov=abs(F[l])-rate[l]
                    if ov>mo: mo=ov
                    if mode==2: rev+=(mu[l]-md[l])*F[l]
                    else: rev+=3.0*(mu[l]*max(0.0,F[l]-rate[l])+md[l]*max(0.0,-F[l]-rate[l]))
                for q in range(nB):
                    hist[hk,q]=mu[Bi[q]]-md[Bi[q]]
                hist[hk,nB]=mo; hist[hk,nB+1]=rev
            # per-MW price: dual ascent on each direction of each line
            if mode==2 or mode==4:
                for l in range(L):
                    mu[l]=max(0.0,mu[l]+kap*(F[l]-rate[l])); md[l]=max(0.0,md[l]+kap*(-F[l]-rate[l]))
            # overload penalty: raised by the overload, never lowered
            elif mode==3:
                for l in range(L):
                    mu[l]=mu[l]+kap*max(0.0,F[l]-rate[l]); md[l]=md[l]+kap*max(0.0,-F[l]-rate[l])
        # firm's turn: the same random trial move as in adapt.py
        f=np.random.randint(3)
        npair=1 if np.random.random()<0.5 else 2
        g1=gs[f,np.random.randint(ng[f])]; j1=np.random.randint(nJ)
        g2=gs[f,np.random.randint(ng[f])]; j2=np.random.randint(nJ)
        dl1=np.random.normal()*sd*max(0.02,1.0-t/T)
        dl2=-dl1*np.random.random() if npair==2 else 0.0
        if npair==2 and g1==g2 and j1==j2: continue
        # proposed new values
        n1=s[g1,j1]+dl1
        if n1<0: n1=0.0
        e1=n1-s[g1,j1]
        e2=0.0
        if npair==2:
            n2=s[g2,j2]+dl2
            if n2<0: n2=0.0
            e2=n2-s[g2,j2]
        if e1==0.0 and e2==0.0: continue
        # capacity
        Pn1=P[g1]+e1
        if g2==g1: Pn1+=e2
        if Pn1>Pmax[g1]: continue
        if npair==2 and g2!=g1 and P[g2]+e2>Pmax[g2]: continue
        # profit change of firm f
        dS=np.zeros(nJ); dS[j1]+=e1; dS[j2]+=e2
        dprof=0.0
        nl=1 if (npair==1 or j2==j1) else 2
        for k in range(nl):
            j=j1 if k==0 else j2
            dn=d[j]+dS[j]; Sn=Sf[f,j]+dS[j]
            dprof+=(alpha-beta[j]*dn)*Sn-(alpha-beta[j]*d[j])*Sf[f,j]
        dP=np.zeros(NG); dP[g1]+=e1
        if npair==2: dP[g2]+=e2
        for g in range(NG):
            if dP[g]!=0.0:
                Pn=P[g]+dP[g]
                dprof-=0.5*cq[g]*(Pn*Pn-P[g]*P[g])+dl[g]*dP[g]
        # flow change
        dF=PT[:,g1,j1]*e1
        if npair==2: dF=dF+PT[:,g2,j2]*e2
        Fn=F+dF
        if mode==0:
            ok=True
            for l in range(L):
                if abs(Fn[l])>rate[l]+1e-9 and abs(Fn[l])>abs(F[l]): ok=False; break
            if not ok: continue
        elif mode==1:
            for q in range(nB):
                l=Bi[q]
                dprof-=lv[q]*(max(0.0,sgB[q]*Fn[l]-rate[l])-max(0.0,sgB[q]*F[l]-rate[l]))
        elif mode==2:
            for l in range(L):
                dprof-=(mu[l]-md[l])*dF[l]
        else:
            for l in range(L):
                dprof-=mu[l]*(max(0.0,Fn[l]-rate[l])-max(0.0,F[l]-rate[l]))+md[l]*(max(0.0,-Fn[l]-rate[l])-max(0.0,-F[l]-rate[l]))
        if dprof<=0: continue
        # accept
        s[g1,j1]+=e1; P[g1]+=e1; Sf[f,j1]+=e1; d[j1]+=e1
        if npair==2:
            s[g2,j2]+=e2; P[g2]+=e2; Sf[f,j2]+=e2; d[j2]+=e2
        F=Fn
    return s,P,Sf,mu-md

# command line: mode, runs, trial moves, kappa, K, tag
if __name__=='__main__':
    mode=int(sys.argv[1]); R=int(sys.argv[2]); T=int(sys.argv[3]); kap=float(sys.argv[4]); K=int(sys.argv[5]); tag=sys.argv[6]
    out=[]; t0=time.time()
    for r in range(R):
        hist=np.zeros((T//K+1,nB+2))
        s,Pv,Sf,mu=run2(r,T,mode,np.zeros(nB),kap,K,0.5,PT,beta,cq,dl,Pmax,firm,rate,Bi,sgB,alpha,hist)
        o=outcome(Pv,Sf); out.append(dict(P=Pv,S=Sf,mu=mu,W=o['W'],CS=o['CS'],prof=o['prof'],p8=o['p'][list(J).index(7)],F=o['F'],hist=hist))
    np.save('ad2_%s.npy'%tag,out,allow_pickle=True)
    W=np.array([x['W'] for x in out]); PR=np.array([x['prof'] for x in out]); ov=np.array([(np.abs(x['F'])-rate).max() for x in out]); MU=np.array([x['mu'][B] for x in out])
    print(tag,'time %.0fs'%(time.time()-t0),'W %.1f-%.1f'%(W.min(),W.max()),'prof',[('%.0f-%.0f'%(PR[:,f].min(),PR[:,f].max())) for f in range(3)],'maxover %.2f-%.2f'%(ov.min(),ov.max()),'lam min',np.round(np.abs(MU).min(0),2),'max',np.round(np.abs(MU).max(0),2),flush=True)
