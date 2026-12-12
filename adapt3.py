"""Adaptive play on the three-bus case (Hobbs 2001), all enforcement rules.
A random firm proposes a random change to one sale (or a shift between two buses) and keeps it
if its payoff under the rule increases. Trial sizes shrink over the run.
mode 0 hard limit, 1 overload penalty lam, 2 adjusting per-MW price (update every K moves)."""
import numpy as np, numba as nb, sys
# data of the three-bus case: demand alpha, beta at buses 1-3, marginal costs of firms 1 and 2;
# G[f,j] = PTDF of line 1-2 when firm f sells 1 MW at bus j; Fbar = 25 MW limit
alpha=np.array([40,40,32.]); beta=np.array([0.08,0.08,0.0516]); c=np.array([15,20.])
G=np.array([[0,2/3,1/3],[-2/3,0,-1/3]]); Fbar=25.0

@nb.njit(cache=True)
# One run of adaptive play. mode 0 hard limit, 1 penalty lam, 2 adjusting price (step kap every K moves).
# s0max: initial sales drawn uniformly from [0, s0max] (80 MW in the paper). Returns sales s, flow F, final price tau.
def run(seed,T,mode,lam,kap,K,sd,alpha,beta,c,G,Fbar,s0max):
    np.random.seed(seed)
    s=np.random.random((2,3))*s0max; q=s[0]+s[1]; F=0.0; tau=0.0
    for f in range(2):
        for j in range(3): F+=G[f,j]*s[f,j]
    for t in range(T):
        # regulator: every K moves, raise the price if the line is overloaded (lower it if below the limit)
        if mode==2 and t%K==0: tau=max(0.0,tau+kap*(F-Fbar))
        # firm's trial move: change one sale by a normal step, sometimes with an opposite change at another bus
        f=np.random.randint(2); j1=np.random.randint(3)
        two=np.random.random()<0.5
        j2=np.random.randint(3)
        d1=np.random.normal()*sd*max(0.01,1.0-t/T)
        e1=max(0.0,s[f,j1]+d1)-s[f,j1]
        e2=0.0
        if two and j2!=j1: e2=max(0.0,s[f,j2]-e1*2.0*np.random.random())-s[f,j2]
        if e1==0.0 and e2==0.0: continue
        # the firm's profit change from the move
        dp=0.0
        for j,e in ((j1,e1),(j2,e2)):
            if e!=0.0:
                dp+=(alpha[j]-beta[j]*(q[j]+e))*(s[f,j]+e)-(alpha[j]-beta[j]*q[j])*s[f,j]-c[f]*e
        dF=G[f,j1]*e1+G[f,j2]*e2; Fn=F+dF
        # enforcement rule: hard limit rejects moves that worsen an overload; penalty/price subtract the charge change
        if mode==0:
            if Fn>Fbar+1e-9 and Fn>F: continue
        elif mode==1:
            dp-=lam*(max(0.0,Fn-Fbar)-max(0.0,F-Fbar))
        else:
            dp-=tau*dF
        # keep the move only if the firm gains
        if dp<=0: continue
        s[f,j1]+=e1; q[j1]+=e1
        if e2!=0.0: s[f,j2]+=e2; q[j2]+=e2
        F=Fn
    return s,F,tau

def implied_mu(s):
    """firm multipliers from the first-order conditions at buses where the firm loads the line"""
    q=s.sum(0); mu=[]
    for f in range(2):
        js=[j for j in range(3) if G[f,j]!=0 and s[f,j]>1e-6]
        mu.append(np.mean([(alpha[j]-beta[j]*(q[j]+s[f,j])-c[f])/G[f,j] for j in js]))
    return np.array(mu)

def outcome(s):
    q=s.sum(0); p=alpha-beta*q; prof=(s*p).sum(1)-c*s.sum(1); CS=(0.5*beta*q**2).sum()
    return prof,CS,CS+prof.sum()

# 40 runs per rule with seeds 0..39; Run:  python adapt3.py 80 _rand   -> ad3_rand.npy (Table III, Fig. 2)
if __name__=='__main__':
    R=40; T=400000; s0max=float(sys.argv[1]) if len(sys.argv)>1 else 0.0; tag=sys.argv[2] if len(sys.argv)>2 else ''
    rules=[('hard',0,0.0),('pen3',1,3.0),('pen4.18',1,4.18),('pen6',1,6.0),('pen12',1,12.0),('price',2,0.0)]
    res={}
    for name,m,lam in rules:
        out=[]
        for r in range(R):
            s,F,tau=run(r,T,m,lam,0.1,500,1.0,alpha,beta,c,G,Fbar,s0max)
            prof,CS,W=outcome(s); out.append(dict(s=s,F=(G*s).sum(),mu=implied_mu(s),prof=prof,CS=CS,W=W,tau=tau))
        res[name]=out
        F=np.array([o['F'] for o in out]); MU=np.array([o['mu'] for o in out]); W=np.array([o['W'] for o in out])
        print('%-8s F %.2f-%.2f  mu1 %.2f-%.2f  mu1+mu2 %.2f-%.2f  W %.1f-%.1f %s'%(name,F.min(),F.max(),MU[:,0].min(),MU[:,0].max(),
              MU.sum(1).min(),MU.sum(1).max(),W.min(),W.max(),('tau %.3f-%.3f'%(min(o['tau'] for o in out),max(o['tau'] for o in out))) if m==2 else ''),flush=True)
    np.save('ad3%s.npy'%tag,res,allow_pickle=True)
