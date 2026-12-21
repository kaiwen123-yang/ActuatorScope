"""E8. Factorial queue/pulse challenge and paired zero-shot evaluation of the E4/E5 models."""
from common import *
import observer as ob, plantdata as pd, mechanics as m, coupled
import synthetic
from scipy.linalg import expm
from concurrent.futures import ProcessPoolExecutor
import torch as t
import sys

ROOT=RUN/"er/queue"
ROOT.mkdir(exist_ok=True,parents=True)
N=4096
VARS=("plain","random","signed","refine_plain","refine_random","refine_signed","refine_reverse","drive")
NAMES=("plain","random","signed","drive","refine_plain","refine_signed","refine_random","refine_reverse","gn3")
def stamp():return np.array([sha(Path(i)) for i in (__file__,pd.__file__,ob.__file__,m.__file__,coupled.__file__)])

def simulation(p,hist,d,lag,virtual=False,central=False):
    """One fixed time queue. Same correction probes as the original observer."""
    count=1 if central else 5
    n=len(p)
    par=p.repeat(count,0)
    par[:,[7,3]]*=1+(d[:,None]+ob.PERTURB[:count]).reshape(-1,2)
    P=np.stack([expm(synthetic.matrix(*r)*pd.STEP)[:5] for r in par])
    a=P[:,:,:5]
    b=P[:,:,5]
    x=np.zeros_like(b)
    old=np.zeros(len(x))
    trace=[]
    for goal in hist.T:
        u=goal.repeat(count)
        for k in range(pd.SAMPLES):
            x=np.einsum("nij,nj->ni",a,x)+b*(old if lag and k==0 else u)[:,None]
        trace.append(x[:,[0,4]]);old=u
    result=np.stack(trace,1).reshape(n,count,pd.H,2)
    if not virtual:return result,None
    z=x[:,None,:].repeat(2,1)
    prev=old[:,None]
    paths=[]
    for j in range(16):
        cmd=old[:,None]+np.array([-.02,.02]) if j<8 else old[:,None]
        z=np.einsum("nij,nkj->nki",a,z)+b[:,None,:]*(prev if lag else cmd)[:,:,None]
        prev=cmd
        torque=par[:,2,None]*(z[:,:,0]-z[:,:,2])+par[:,3,None]*(z[:,:,1]-z[:,:,3])
        paths.append(np.stack([(z[:,:,2]-old[:,None])/.01,z[:,:,4]/.3,torque/.2],-1))
    y=np.stack(paths,2)
    val=np.concatenate([y[:,:,-1,:1],np.abs(y[:,:,:,1:]).max(2)],2)
    return result,(val[:,1]-val[:,0]).reshape(n,count,3)

def hypothesis(p,hist,obs,lag):
    d=np.zeros((len(p),2))
    scale=np.array([.001,.025])
    for j in range(3):
        y,v=simulation(p,hist,d,lag,j==0)
        e=(obs-y[:,0])/scale
        J=(ob.jac(y)/scale).transpose(0,2,3,1)
        info=np.einsum("ntej,ntek->ntjk",J,J).cumsum(1)
        rhs=np.einsum("ntej,nte->ntj",J,e).cumsum(1)
        update=np.linalg.solve(info+np.eye(2)*4.,rhs[...,None])[...,0]
        estimate=np.clip(d[:,None]+update,-ob.BOUND,ob.BOUND)
        d=estimate[:,-1]
        if j==0:
            first=d.copy()
            change=np.diff(estimate,axis=1,prepend=np.zeros_like(estimate[:,:1]))
            msg=np.einsum("ntj,njp->ntp",change,ob.jac(v))
            tokens=np.concatenate([hist[:,:,None],np.diff(hist,axis=1,prepend=0)[:,:,None],obs,e,
                            J.reshape(len(p),pd.H,4),estimate,change,msg],2)
    signal=simulation(p,hist,d,lag,False,True)[0][:,0]
    residual=np.mean(((signal-obs)/scale)**2,axis=(1,2))
    return dict(tokens=tokens,message=msg,gn1=first,gn3=d,score=residual)

def identify(p,hist,obs,validate):
    a=hypothesis(p,hist,obs,False)
    b=hypothesis(p,hist,obs,True)
    if validate:
        base=ob.encode(p[:4],hist[:4],obs[:4])
        for k in ("tokens","message","gn1","gn3"):np.testing.assert_allclose(a[k][:4],base[k],atol=1e-7)
    choose=b["score"]<a["score"]
    pack={"choice":choose.astype(float)}
    for name in ("tokens","message","gn1","gn3"):
        pick=np.where(choose.reshape([-1]+[1]*(a[name].ndim-1)),b[name],a[name])
        pack[name]=np.stack([a[name],pick],1)
    return pack

def generate(j):
    path=ROOT/f"{j}.npz"
    if path.exists():
        check(np.array_equal(np.load(path)["stamp"],stamp()),"block")
        return
    pd.SPLITS["stress"]=(366201,N)
    p,d,hist,plan,ext=pd.inputs("stress",j)
    arrays=dict(p=p,hist=hist,plan=plan,latent=d)
    for lag in (0,1):
        observed=None
        for pulse in (0,1):
            y,z,_=pd.reference(p,d,hist,plan,ext*pulse,bool(lag))
            arrays[f"y{lag}{pulse}"]=z
            if observed is not None:np.testing.assert_array_equal(y,observed)
            observed=y
        # Inputs are limited to the past, independently of the pulse. True lag never enters identify().
        obs=np.rint(observed/[.0005,.01])*[.0005,.01]
        out=identify(p,hist,obs,j==0)
        for k,v in out.items():arrays[f"{k}{lag}"]=v
    save(path,stamp=stamp(),**arrays)

def delayed_branch(p,d,hist,plan,choice):
    A,b,scale=m.transition(p,d)
    h=hist.repeat_interleave(pd.SAMPLES,1)
    timed=t.where(choice[:,None],t.cat([t.zeros_like(h[:,:1]),h[:,:-1]],1),h)
    cut=m.scan(A,b,timed/scale[5])[:,-1]
    post=plan.repeat_interleave(pd.SAMPLES,2)
    old=t.cat([hist[:,-1,None,None].expand(-1,3,1),post[:,:,:-1]],2)
    command=t.where(choice[:,None,None],old,post)
    y=m.scan(A.repeat_interleave(3,0),b.repeat_interleave(3,0),command.flatten(0,1)/scale[5],
             cut.repeat_interleave(3,0)).view(len(p),3,-1,5)*scale[:5]
    tau=p[:,2,None,None]*(y[...,0]-y[...,2])+(p[:,3]*(1+d[:,1]))[:,None,None]*(y[...,1]-y[...,3])
    return t.stack([y[...,2],y[...,4],tau],-1)

def load():
    records={}
    for j in range(N//pd.BLOCK):
        with np.load(ROOT/f"{j}.npz") as a:
            check(np.array_equal(a["stamp"],stamp()),"version")
            for k in a.files:
                if k!="stamp":records.setdefault(k,[]).append(a[k])
    return {k:t.tensor(np.concatenate(v),dtype=t.float32,device="cuda") for k,v in records.items()}

def model(name,s):
    path=coupled.ROOT/f"{name}_{s}.pt"
    r=json.loads(path.with_suffix(".json").read_text())
    ck=t.load(path,weights_only=True,map_location="cuda")
    check(r["weights"]==sha(path) and ck["sig"]==r["signature"] and ck["sig"]["code"]==coupled.fingerprint(),"frozen")
    net=coupled.Coupled(name).cuda()
    net.load_state_dict(ck["net"])
    return net.eval(),ck["scale"]

@t.inference_mode()
def evaluate():
    coupled.setup(3601)
    a=load();rows={};selection=[]
    for lag in (0,1):
        pick=a[f"choice{lag}"].bool()
        selection.append(int((pick==bool(lag)).sum()))
        for bank in (0,1):
            choose=pick if bank else t.zeros_like(pick)
            first=a[f"gn1{lag}"][:,bank]
            msg=a[f"message{lag}"][:,bank]
            token=t.cat([a[f"tokens{lag}"][:,bank],a["p"][:,None].expand(-1,pd.H,-1)],2)
            if bank==0:
                small=(a["p"][:8],first[:8],a["hist"][:8],a["plan"][:8])
                t.testing.assert_close(delayed_branch(*small,choose[:8]),m.branch(*small)[0])
            for name in NAMES:
                for s in SEEDS:
                    if name=="gn3":coeff=a[f"gn3{lag}"][:,bank]
                    else:
                        net,scale=model(name,s)
                        x=((token-scale[0])/scale[1]).clamp(-8,8)
                        coeff=t.cat([net(f,g,h) for f,g,h in zip(x.split(512),msg.split(512),first.split(512))])
                    z=delayed_branch(a["p"],coeff,a["hist"],a["plan"],choose)
                    out=m.outcome(z,a["plan"][:,0])
                    # Identical predictions for both posterior pulse labels.
                    for pulse in (0,1):
                        target=a[f"y{lag}{pulse}"]
                        true=m.outcome(target,a["plan"][:,0])
                        metrics=m.evaluate(z,target,out,true,coeff,a["latent"]).cpu().numpy().astype(float)
                        rows.setdefault(f"{lag}{pulse}_{bank}_{name}",[]).append(metrics)
            print("checked",lag,bank,selection,flush=True)
    save(ROOT/"rows.npz",stamp=stamp(),selection=np.array(selection),**{k:np.stack(v) for k,v in rows.items()})

def score():
    a=np.load(ROOT/"rows.npz")
    check(np.array_equal(a["stamp"],stamp()),"code")
    scores={};pairs={}
    for cell in ("00","01","10","11"):
        table={f"{b}_{k}":a[f"{cell}_{b}_{k}"] for b in (0,1) for k in NAMES}
        check(all(z.shape==(3,N,len(m.COLUMNS)) and np.isfinite(z).all() for z in table.values()),"rows")
        scores[cell]={k:m.summarize(v) for k,v in table.items()}
        p={k+"_queue":coupled.compare(table["1_"+k],table["0_"+k]) for k in NAMES}
        for b in ("0_","1_"):
            for baseline in ("plain","random","gn3","refine_plain","refine_random","refine_reverse"):
                v=b+("signed" if baseline in ("plain","random") else "refine_signed")
                p[v+"_over_"+baseline]=coupled.compare(table[v],table[b+baseline])
        pairs[cell]=p
    report("e8",seed=366201,parents=N,correct_queues=a["selection"].tolist(),
       columns=m.COLUMNS,scores=scores,pairs=pairs)

if __name__=="__main__":
    verify()
    if sys.argv[1]=="make":
        with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",12))) as ex:
            print(list(ex.map(generate,range(N//pd.BLOCK))))
    elif sys.argv[1]=="run":evaluate()
    else:score()
