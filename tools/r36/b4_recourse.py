"""Offline first-disagreement response data. Compare all five interventions, then let each
trajectory re-estimate the device and continue under the strong 8-world feedback policy."""
from common import *
import b3_filter as learner,b3_roll as flow,b2_plant as b,b2_valuebase as v,b2_fork as f
import torch as t,sys
from concurrent.futures import ThreadPoolExecutor
ROOT=b.HOME/"dispute_control"
ROOT.mkdir(exist_ok=True)
CHALLENGERS=("joint","matched","profile","tempered","point","robust","low")
def ptr(tag,i,k):
    if k in learner.m.MODES or k in learner.PHYSICAL:return learner.path(tag,i,learner.name(k,"avg",8,0,0))
    return flow.path(tag,k,12,i)
def record(tag,i,k,s):
    if k in learner.m.MODES or k in learner.PHYSICAL:
        expected=learner.sig(tag,i,learner.name(k,"avg",8,0,0),k,learner.seedset(0))
    else:expected=flow.sig(tag,i,k,12)
    np.testing.assert_array_equal(s["sig"],expected)
def src():return [*learner.source(),sha(Path(__file__))]
def block(tag,i):
    sources=[sha(ptr(tag,i,k)) for k in ("avg",*CHALLENGERS)]
    with np.load(ptr(tag,i,"avg"))as base:
        record(tag,i,"avg",base)
        nominal=base["moves"].astype(int)
        payment=base["truth"]
        selected=[];q=[];own=[]
        early=base["packets"]
        truth=f.inputs(tag,i)
        row=np.arange(len(nominal))
        for k in CHALLENGERS:
            with np.load(ptr(tag,i,k)) as z:
                record(tag,i,k,z)
                alt=z["moves"].astype(int)
                disagree=nominal!=alt
                first=disagree.argmax(1)
                valid=disagree.any(1)
                stamp=np.where(valid,first,12)
                known=np.arange(60)[None]<36+2*stamp[:,None]
                np.testing.assert_array_equal(early[known],z["packets"][known])
                selected.append(np.where(valid,5*first+alt[row,first],-1))
                q.append(z["price"][row,first,:,:9])
                own.append(z["truth"])
        pr=np.stack(selected,1)
        # Pick all cuts where a challenger departs for the first time. Only this subset is materialized.
        eligible=((pr[:,:,None]>=0)&(pr[:,:,None]//5==np.arange(12)[None,None])).any(1)
        rows,k=np.nonzero(eligible)
        return dict(index=rows+i*6,cut=k,moves=nominal[rows],actual=payment[rows],
                    exits=pr[rows],model=np.stack(q,1)[rows],following=np.stack(own,1)[rows],
                    base=base["price"][rows,k,:,:9],original=base["base"][rows,k],
                    identity=np.array(sources)),tuple(x[rows] for x in truth)
def collect(tag):
    with ThreadPoolExecutor(5) as pool:
        pairs=list(pool.map(lambda i:block(tag,i),range(0,b.SPLITS[tag][1],32)))
    table={k:np.concatenate([r[0][k]for r in pairs])for k in pairs[0][0]}
    x=tuple(np.concatenate(rows)for rows in zip(*[r[1]for r in pairs]))
    check(np.unique(table["index"]*12+table["cut"]).size==len(x[0]),"events")
    return table,x
def path(tag):return ROOT/f"{tag}.npz"
def stamp(table):return np.array([*src(),*table["identity"]])
def force(cut):
    def propose(ctx,z,k,orig,mode):
        proposal,cost,active,error=flow.choose(ctx,z,k,orig,"avg")
        given=t.arange(len(z),device=z.device)%5
        applied=t.where(cut==k,given,proposal)
        return applied,cost,active,error
    return propose
@t.inference_mode()
def run(tag,size):
    verify();learner.m.base.old.setup(4101,.155)
    check(tag in ("dev","cal") and 0<size<=112,"development")
    table,truth=collect(tag);n=len(truth[0]);receipt=stamp(table)
    target=path(tag);tic=time.monotonic()
    if target.exists():
        with np.load(target)as w:np.testing.assert_array_equal(receipt,w["sig"])
        return
    print("events",tag,n,flush=True)
    full=[]
    for j in range(0,n,size):
        sl=slice(j,j+size)
        part=ROOT/f"{tag}_{size}_{j:05d}.npz"
        k=table["cut"][sl];row=np.arange(len(k))
        if part.exists():
            with np.load(part)as r:
                np.testing.assert_array_equal(r["sig"],receipt);out={h:r[h]for h in ("truth","fine","moves")}
        else:
            inputs=tuple(col[sl].repeat(5,0)for col in truth)
            cut=t.as_tensor(k.repeat(5),device="cuda")
            y=flow.live(inputs,"avg",policy=force(cut))
            out={h:y[h].reshape(len(k),5,-1) for h in ("truth","fine","moves")}
            reference=table["moves"][sl]
            original=reference[row,k]
            np.testing.assert_array_equal(out["moves"][row,original],reference)
            np.testing.assert_allclose(out["truth"][row,original],table["actual"][sl],rtol=1.e-8,atol=1.e-7)
            check((out["moves"][row,:,k]==np.arange(5)[None]).all(),"forced")
            prior=(np.arange(12)[None,None,:]<k[:,None,None])
            check(not bool(((out["moves"]!=reference[:,None])&prior).any()),"command prefix")
            save(part,sig=receipt,**out)
        full.append(out)
        print(tag,j,n,round(time.monotonic()-tic,2),t.cuda.max_memory_allocated()//2**20,flush=True)
    save(target,sig=receipt,**{k:a for k,a in table.items()if k!="identity"},
         **{"revert_"+k:np.concatenate([s[k]for s in full])for k in full[0]})
if __name__=="__main__":run(sys.argv[1],int(sys.argv[2]))
