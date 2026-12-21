"""Attribution only. Recreate two saved P19 interventions; restore matched subsets of exact physics."""
from common import *
from concurrent.futures import ProcessPoolExecutor
import p19_bench as sim
import p19_reference as ref

N=4096
BITS=["history","drive","mechanics","external"]
def block(job):
    tag,start=job
    dest=DATA/"diagnose"/f"{tag}_{start}.npz"
    code=sha(Path(__file__))
    if dest.exists():
        with np.load(dest) as d:
            check(d['code'].item()==code,"stale")
            return d['result']
    root=361811 if tag=="nominal" else 361812
    sim.SEEDS["dev"]=(root,N)
    raw=sim.batch("dev",start)
    pick=np.arange(32)*8+((start+np.arange(32))//4)%8
    orig,par,m,ext,refq=[raw[k][pick].copy() for k in ("u","params","mech","external","ref")]
    if tag=="shift":
        par[:,4]*=1.65;m[:,:2]*=1.4
        ext[:,277:339]+=.23*np.where(np.arange(32)%2,1.,-1.)[:,None]
    rng=np.random.default_rng([root,start])
    pre=orig[:,:1]+rng.uniform(.035,.18,(32,1))*np.sin(np.arange(400)[None]*rng.uniform(.01,.055,(32,1)))
    history=np.c_[pre,orig[:,::20].repeat(20,1)]
    load=np.c_[np.zeros_like(pre),ext[:,:240]]
    refplan=refq[:,::20];reference=refplan.repeat(20,1)
    plans=np.tile(reference[:,None],(1,3,1))
    plans[:,:,:20]+=np.array([0.,-.02,.02])[None,:,None]
    plant=ref.build(RUN/"tmp/phys",True)
    prior=par.copy();prior[:,7]=2;prior[:,10:13]=[.45,12.,5000.]
    neutral=m.copy();neutral[:,0:3]=[160.,.28,0.]
    with np.load(DATA/"independent"/f"{tag}_{start}.npz") as d:
        y=d["truth"]
    cost=lambda a:a[:,:,0]+2*a[:,:,1]+2*a[:,:,2]
    b=cost(y);scores=[]
    for bits in range(16):
        pp=par.copy() if bits&2 else prior.copy()
        mm=m if bits&4 else neutral
        if not bits&4:pp[:,4]=.006;pp[:,15]=1.
        force=load if bits&8 else np.zeros_like(load)
        start_t=0 if bits&1 else 400
        hist=history[:,start_t:]
        steps=64 if bits==15 else 16
        state=sim.rollout(plant,sim.initial(hist),pp,mm,force[:,start_t:],hist[:,None],np.zeros((32,1)),steps)[1]
        ext_f=ext[:,240:] if bits&8 else np.zeros_like(ext[:,240:])
        tr=sim.rollout(plant,state[:,0],pp,mm,ext_f,plans,np.zeros((32,3)),steps)[0]
        hat=np.stack([1e3*np.sqrt(((tr[...,4]-reference[:,None])**2).mean(2)),abs(tr[...,2]).max(2),abs(tr[...,3]).max(2)],2)
        if bits==15:np.testing.assert_array_equal(hat,y)
        a=cost(hat);j=a.argmin(1);ids=np.arange(32)
        scores.append(np.stack([b[ids,j]-b.min(1),np.abs((a[:,1:]-a[:,:1])-(b[:,1:]-b[:,:1])).mean(1),
            np.abs(hat[:,:,2]-y[:,:,2]).mean(1),(y[ids,j,2]-hat[ids,j,2]>.1).astype(float)],1))
    result=np.stack(scores,1)
    save(dest,result=result,code=np.array(code))
    return result

def main():
    verify()
    (DATA/"diagnose").mkdir(exist_ok=True)
    ref.build(RUN/"tmp/phys",True)
    tables={}
    with ProcessPoolExecutor(int(os.environ.get("AS_WORKERS",15))) as pool:
        for tag in ("nominal","shift"):
            x=np.vstack(list(pool.map(block,[(tag,j) for j in range(0,N,32)])))
            check(x.shape==(4096,16,4) and np.isfinite(x).all() and x[:,15].max()<1.e-8,"score")
            table={};effects={}
            for mask in range(16):
                table[str(mask)]=x[:,mask].mean(0).tolist()
            for i,label in enumerate(BITS):
                off=[k for k in range(16) if not k&(1<<i)]
                delta=(x[:,off]-x[:,[j+(1<<i) for j in off]]).mean(1)
                rng=np.random.default_rng(361816)
                bs=np.vstack([delta[rng.integers(N,size=(50,N))].mean(1) for _ in range(200)])
                effects[label]=dict(reduction=delta.mean(0).tolist(),ci=np.quantile(bs,[.025,.975],axis=0).tolist())
            tables[tag]=dict(arms=table,paired=effects)
    report("diagnose",parents=8192,fields=["regret","effect_mae","peak_shaft_mae_Nm","under_rate"],
           bits=BITS,results=tables)
if __name__=="__main__":main()
