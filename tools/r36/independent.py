"""Frozen S -> independent P19 RK4 forward test. No device API, no new model fitting."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import p19_bench as sim
import p19_reference as ref
import sys

VIEWS=("nominal","heavy","shift","dense_q")
N=4096

def block(job):
    tag,start=job
    p=DATA/"independent"/f"{tag}_{start}.npz"
    digest=sha(Path(__file__))
    if p.exists():
        with np.load(p) as z:
            check(z["digest"].item()==digest,"version")
            return p
    root=361811 if tag!="shift" else 361812
    sim.SEEDS["dev"]=(root,N)
    raw=sim.batch("dev",start)
    pick=np.arange(32)*8+((start+np.arange(32))//4)%8
    orig,par,m,ext,refq=[raw[k][pick].copy() for k in ("u","params","mech","external","ref")]
    if tag in ("heavy","shift"):par[:,4]*=1.65
    if tag=="shift":
        m[:,:2]*=1.4
        ext[:,277:339]+=.23*np.where(np.arange(32)%2,1.,-1.)[:,None]
    rng=np.random.default_rng([root,start])
    pre=orig[:,:1]+rng.uniform(.035,.18,(32,1))*np.sin(np.arange(400)[None]*rng.uniform(.01,.055,(32,1)))
    # Buffer a common 20 ms held command for each past interval. Include the current state just before a new command.
    history=np.c_[pre,orig[:,::20].repeat(20,1)]
    load=np.c_[np.zeros_like(pre),ext[:,:240]]
    plant=ref.build(RUN/"tmp/phys",True)
    tr,x,_=sim.rollout(plant,sim.initial(history),par,m,load,history[:,None],np.zeros((32,1)),64)
    z=np.concatenate([tr[:,0,420:640:20][:,:,[0,2]],x[:,0][:,None,[0,4]]],1)
    qstep=np.deg2rad(.1)/(6 if tag=="dense_q" else 1)
    q=np.round(z[:,:,0]/qstep)*qstep
    i=np.round(z[:,:,1]*100)/100
    u=orig[:,::20]
    delta=lambda y:np.diff(y,axis=1,prepend=y[:,:1])
    obs=np.stack([delta(q),u-q,delta(u),i,delta(i),q-q[:,-1:],np.tile([0]+[.02]*11,(32,1))],2)
    refplan=refq[:,::20];relative=refplan-q[:,-1:]
    plans=np.tile(refplan[:,None].repeat(20,2),(1,3,1))
    plans[:,:,:20]+=np.array([0.,-.02,.02])[None,:,None]
    target=sim.rollout(plant,x[:,0],par,m,ext[:,240:],plans,np.zeros((32,3)),64)[0]
    rms=1000*np.sqrt(np.mean((target[...,4]-refplan[:,None,:].repeat(20,2))**2,-1))
    truth=np.stack([rms,abs(target[...,2]).max(2),abs(target[...,3]).max(2)],-1)
    check(obs.shape==(32,12,7) and np.isfinite(truth).all(),"record")
    save(p,obs=obs,reference=relative,truth=truth,digest=np.array(digest))
    return p

def generate():
    verify();(DATA/"independent").mkdir(exist_ok=True)
    ref.build(RUN/"tmp/phys",True)
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",14))) as ex:
        for tag in VIEWS:
            if tag=="dense_q":continue
            list(ex.map(block,[(tag,j) for j in range(0,N,32)]))
            print("RK4",tag,N,flush=True)
        list(ex.map(block,[("dense_q",j) for j in range(0,N,32)]))
    for first in range(0,N,32):
        a,b=[np.load(DATA/"independent"/f"{tag}_{first}.npz") for tag in ("nominal","dense_q")]
        np.testing.assert_array_equal(a["truth"],b["truth"])
        np.testing.assert_array_equal(a["obs"][:,:,3],b["obs"][:,:,3])

def score():
    import torch as th
    import worlds,worldfit as wf
    verify();th.set_num_threads(1);th.set_float32_matmul_precision("highest")
    th.cuda.set_per_process_memory_fraction(.18)
    _,normalize,stats=wf.load("S")
    P,par=worlds.param_bank(worlds.N)
    th.testing.assert_close((par.float()-stats[1])/stats[2],normalize)
    out={}
    for tag in VIEWS:
        records=[]
        for j in range(0,N,32):
            with np.load(DATA/"independent"/f"{tag}_{j}.npz") as a:
                check(a["digest"].item()==sha(Path(__file__)),"stage")
                records.append([a[k] for k in ("obs","reference","truth")])
        obs,plan,truth=[np.concatenate(r) for r in zip(*records)]
        chunks=[]
        for i in range(0,N,256):
            x=worlds.gpu(obs[i:i+256])
            cut,prev,w,e,m=worlds.encode(x,P,par)
            vals=worlds.outcomes(cut,prev,worlds.gpu(plan[i:i+256]).T,P,par)
            chunks.append([v.float() for v in (x,w,e,m,vals)])
        x,w,e,m,vals=[th.cat(r) for r in zip(*chunks)]
        test=((x/stats[0]).clamp(-8,8),w,e.transpose(1,2).flatten(2).asinh(),m,vals,worlds.gpu(truth).float())
        data={}
        for k in ("prior","plain","plain_pair","signed","signed_pair","scrambled_pair"):
            values=[]
            for s in SEEDS:
                if k=="prior":net=k
                else:
                    net=wf.BankNet(k.replace("_pair","")).cuda()
                    net.load_state_dict(th.load(RUN/"models/physical3"/f"{s}_{k}.pt",map_location="cpu",weights_only=True)["net"])
                    net.eval()
                values.append(wf.evaluate(net,test,normalize))
            data[k]=np.stack(values)
        save(DATA/("independent_"+tag+".npz"),**data)
        summary={}
        for k,b in data.items():
            a=b.mean(0);diff=a[:,4]-data["prior"][:,:,4].mean(0)
            rng=np.random.default_rng(361813)
            ci=np.quantile(np.concatenate([diff[rng.integers(N,size=(100,N))].mean(1) for _ in range(100)]),[.025,.975])
            summary[k]=dict(regret=float(a[:,4].mean()),net_gain=float(a[:,5].mean()),effect_mae=float(a[:,3].mean()),
                     peak_under_rate=float(a[:,8].mean()),harm_gt1_rate=float(a[:,7].mean()),
                     vs_prior=float(diff.mean()),interval=ci.tolist(),tail=float(np.sort(a[:,4])[-205:].mean()))
        out[tag]=summary
        print(tag,{k:round(g["regret"],5) for k,g in summary.items()},flush=True)
    report("independent",parents=8192,views=out)
if __name__=="__main__":
    if sys.argv[1]=="make":generate()
    else:score()
