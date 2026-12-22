"""Causal active-identification fold. Only the first twelve reports enter the probe decision."""
from common import *
import b2_plant as b,b2_data as data,b2_inverse as inv
import sys
from concurrent.futures import ProcessPoolExecutor
DIR=b.HOME/"probe"
DIR.mkdir(exist_ok=True,parents=True)
def sig():return [*inv.source(),sha(Path(__file__))]
def early(d,c,h,sd):
    # Unknown future commands are blanked. Nominal device and scheduled target are retained separately.
    early=inv.fit(d,c,h[:,:12],sd,iters=5,static=True)
    return np.concatenate([early["z5"],np.sqrt(np.diagonal(early["cov"],axis1=1,axis2=2)),
                           early["r"].reshape(len(d),-1)],1)
def path(tag,i):return DIR/f"{tag}_{i:05d}.npz"
def build(ori,seed,i):
    # The planned target is known at the probe time. Outcome and hidden labels stay separate.
    raw=b.draws(seed,i,32);sd,eps=data.noise(seed,i)
    if ori=="fit":
        families=data.readpath(data.data_path(ori,i))["case"][:,0,None]
    else:families=np.broadcast_to(np.arange(6),(32,6))
    records=[]
    for f in families.T:
        bundle=[]
        for k in range(data.N):
            d,z,c=data.context(raw,f,k)
            if ori=="fit":
                h,_,y,_=b.run(d,z,c,b.actions(raw["step"]),sub=4)
                observed=data.obs(h,sd,eps)
            else:
                raise ValueError("use existing development inputs")
            bundle.append({"d":d,"c":c,"h":observed,"y":y})
        records.append({name:np.stack([a[name] for a in bundle],1) for name in ("d","c","h","y")})
    return dict(**records[0],sd=sd,step=raw["step"])
def process(job):
    tag,i=job;base=data.data_path(tag,i)
    stamp=np.array([*sig(),sha(base)])
    dest=path(tag,i)
    if dest.exists():
        with np.load(dest) as f:np.testing.assert_array_equal(f['sig'],stamp)
        return
    raw=data.readpath(base)
    if tag=="fit":
        rows=build(tag,b.SPLITS[tag][0],i)
        for k in ("h","c","d","y"):np.testing.assert_array_equal(rows[k][:,0],raw[k][:,0])
    else:rows=raw
    rep=rows["h"].shape[1]//data.N
    d=rows["d"].reshape(-1,data.N,13);cmd=rows["c"].reshape(-1,data.N,60)
    h=rows["h"].reshape(-1,data.N,36,2)
    y=rows["y"].reshape(-1,data.N,25,14)
    sd=rows["sd"].repeat(rep,0);step=rows["step"].repeat(rep)
    check((h[:,:,:12]==h[:,:1,:12]).all(),"probe input leak")
    check((cmd[:,:,24:]==cmd[:,:1,24:]).all(),"task")
    x0=early(d[:,0],cmd[:,0],h[:,0],sd)
    if tag=="fit":
        loc=inv.fit(d.reshape(-1,13),cmd.reshape(-1,60),h.reshape(-1,36,2),sd.repeat(data.N,0),8)
        estimate=loc["z8"]
    else:
        with np.load(inv.path(tag,i)) as f:
            np.testing.assert_array_equal(f["sig"],[*inv.source(),sha(base)])
            estimate=f["z8"].astype(float)
    pred=b.run(d.reshape(-1,13),estimate,cmd.reshape(-1,60),b.actions(step.repeat(data.N)))[2].reshape(y.shape)
    visible=np.concatenate([d[:,0],cmd[:,0],sd,step[:,None],x0],1)
    # Keeping complete six views facilitates diagnosing counterfactual selection overfit.
    save(dest,sig=stamp,obs=h[:,:1,:12].reshape(-1,12,2),x=visible,truth=y,pred=pred.astype("f"))
def main(tags):
    b.function();verify()
    check(set(tags)<=set(("fit","pilot","cal","dev")),"fold")
    tasks=[(q,j) for q in tags for j in range(0,b.SPLITS[q][1],32)]
    with ProcessPoolExecutor(int(os.getenv("AS_WORKERS",16))) as pool:
        for i,_ in enumerate(pool.map(process,tasks)):
            if i%8==0:print(i+1,len(tasks),flush=True)
    print("complete",tags)
if __name__=="__main__":main(sys.argv[1:])
