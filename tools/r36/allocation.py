"""E25. Generate 6D reference increments by local linear programming, screen by nonlinear replay."""
from common import *
import scipy.optimize as opt
from concurrent.futures import ProcessPoolExecutor
import sixplant as a, armguard as g
import warnings,sys
ROOT=a.ROOT/"alloc25"
ROOT.mkdir(exist_ok=True)
N=128
SEED=367105
STOPS=(145,195)
CAP=np.r_[a.IMAX,a.CAP]
RHO=.05
NAMES=("hold","line_strict","all_strict","line_reserve","all_reserve","all_global","oracle")
def sig():return np.array([sha(Path(__file__)),*g.sig()])

def command(q,d):
    r=np.clip((np.arange(g.b.T)-110)/65.,0.,1.)
    return q+(r*r*(3.-2*r))[:,None]*d

def replay(p,d,F,stop,sub=2):
    return g.execute(p,command(p.q0,d),F,stop,sub)[0]

def proposals(p,F):
    origin=np.zeros(6)
    dx=.003
    basis=np.eye(6)*dx
    base=[];grad=[]
    for stop in STOPS:
        y=replay(p,origin,F,stop)
        jac=np.column_stack([(replay(p,h,F,stop)-replay(p,-h,F,stop))/(2*dx) for h in basis])
        base.append(y);grad.append(jac)
    base=np.array(base);grad=np.array(grad)
    # Costs and peaks are nonsmooth: finite differences only propose, never authorize.
    options=[]
    for rho in (0.,RHO):
        A=[];b=[]
        for v,J in zip(base,grad):
            A.extend([np.r_[J[0],1.],np.r_[J[1],0.]])
            b.extend([0.,0.])
            for k in range(12):
                A.append(np.r_[J[9+k],0.])
                b.append(rho*max(0.,CAP[k]-v[9+k]))
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore",category=opt.OptimizeWarning,message="Unrecognized options.*")
            lp=opt.linprog(np.r_[np.zeros(6),-1.],A_ub=np.array(A),b_ub=np.array(b),bounds=[(-.035,.035)]*6+[(0.,None)],
                           method="highs",options={"threads":1})
        check(lp.success,"LP "+str(lp.message))
        h=lp.x[:6] if lp.x[-1]>1e-7 else origin
        options.extend([h*.4,h])
    line=g.plans(p,F)[:,-1]-p.q0
    bank=np.vstack([line,np.stack(options)])
    bank[0]=0.
    check((bank+p.q0>=p.model.jnt_range[:,0]).all() and (bank+p.q0<=p.model.jnt_range[:,1]).all(),"target bounds")
    return bank

def selection(z):
    diff=z-z[:,:1]
    available=np.arange(z.shape[1])
    changes=diff[:,:,9:21]
    gain=-diff[:,:,0].max(0)
    ok=(diff[:,:,1]<=1e-8).all(0)&(z[:,:,8]==0).all(0)
    def choose(line,rho):
        valid=ok.copy()
        if line:valid&=available<len(g.GAIN)
        if rho is not None:
            slack=rho*np.maximum(0.,CAP-z[:,:1,9:21])
            valid&=(changes<=slack+1.e-8).all((0,2))
        val=np.where(valid,gain,-np.inf)
        return int(val.argmax()) if val.max()>1.e-8 else 0
    return [0,choose(True,0.),choose(False,0.),choose(True,RHO),choose(False,RHO),choose(False,None)]

def run_one(i):
    path=ROOT/f"{i:03d}.npz"
    if path.exists():
        check(np.array_equal(np.load(path)["sig"],sig()),"stale six")
        return
    q,F,theta=a.sample(SEED,i)
    factor=np.random.default_rng([SEED,i,3]).uniform(.85,1.15)
    record=[];scenarios=[];choices=[];directions=[]
    for mass in a.LOADS:
        p=a.Plant(mass,q,np.zeros((2,6)))
        menu=proposals(p,F)
        live=np.linalg.norm(menu,axis=1)>1.e-8
        def simulate(model,amp,stop,sub):
            base=replay(model,menu[0],amp*F,stop,sub)
            return np.stack([replay(model,v,amp*F,stop,sub) if use else base for v,use in zip(menu,live)])
        banks=[]
        for scale,sign in g.WORLDS:
            model=a.Plant(mass,q,sign*np.array([[.18]*6,[.30]*6]))
            for stop in STOPS:banks.append(simulate(model,scale,stop,2))
        banks=np.array(banks)
        pick=selection(banks)
        # Actual outcomes never enter candidate generation or screening.
        truth=a.Plant(mass,q,theta)
        actual=np.stack([simulate(truth,factor,stop,4) for stop in STOPS])
        check(np.isfinite(actual).all() and np.isfinite(banks).all(),"finite")
        choices.append(pick);record.append(actual);scenarios.append(banks);directions.append(menu)
    save(path,sig=sig(),picks=np.array(choices),truth=np.array(record),pred=np.array(scenarios),menu=np.array(directions),factor=np.array(factor))

def score():
    files=[np.load(ROOT/f"{j:03d}.npz") for j in range(N)]
    check(all(np.array_equal(f["sig"],sig()) for f in files),"signature")
    truth,menu,picks=[np.stack([f[k] for f in files]) for k in ("truth","menu","picks")]
    check(truth.shape==(N,2,2,9,27) and picks.shape==(N,2,6),"size")
    rng=np.random.default_rng(367501)
    draws=rng.integers(N,size=(4096,N))
    ii=np.arange(N)
    groups={}
    for j,mass in enumerate(("free","payload")):
        for k,stop in enumerate(STOPS):
            y=truth[:,j,k];b=y[:,0];rows={};means={}
            for e,name in enumerate(NAMES):
                choice=picks[:,j,e] if name!="oracle" else y[:,:,0].argmin(1)
                current=y[ii,choice];diff=current-b;delta=menu[ii,j,choice]
                budget=RHO*np.maximum(CAP-b[:,9:21],0.)
                means[name]=current
                rows[name]=dict(n=int((choice>0).sum()),lp=int((choice>=5).sum()),counts=np.bincount(choice,minlength=9).tolist(),
                    axes_changed=(abs(delta)>1.e-5).sum(0).tolist(),avg=current.mean(0).tolist(),cost_up=int((diff[:,0]>1e-7).sum()),
                    load_up=int((diff[:,1]>1e-7).sum()),peak_up=int((diff[:,9:21]>1e-7).any(1).sum()),
                    beyond_allowance=int((diff[:,9:21]>budget+1e-7).any(1).sum()),outside=int(current[:,8].sum()),
                    over40=int((current[:,3]>40).sum()),I_increase=float(diff[:,9:15].max()),tau_increase=float(diff[:,15:21].max()))
            pairs={}
            for target,base in (("all_strict","line_strict"),("all_reserve","line_reserve"),("all_reserve","hold"),("all_global","hold")):
                d=means[base][:,0]-means[target][:,0]
                pairs[target+"_over_"+base]=dict(gain=d.mean(),interval=np.quantile(d[draws].mean(1),[.025,.975]).tolist(),
                            improved=int((d>1e-7).sum()),worse=int((d< -1e-7).sum()))
            groups[f"{mass}_{stop}"]=dict(rows=rows,pairs=pairs)
    report("e25",parents=N,seed=SEED,rho=RHO,groups=groups,columns=json.loads((OUT/"e24.json").read_text())["columns"])
if __name__=="__main__":
    verify()
    if "score" not in sys.argv:
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
            for j,_ in enumerate(pool.map(run_one,range(2 if "smoke" in sys.argv else N))):
                if (j+1)%8==0:print("parents",j+1,flush=True)
    if "smoke" not in sys.argv:score()
