"""Evaluate active identification with its own subsequent sensor and control history.
All selected actions are retained. An extra frozen-command replay separates carryover from replanning."""
from common import *
import b3_prepare as prep,b3_active as active,b3_filter as update,b3_roll as live,b3_compare as compare
import b2_plant as b,b2_fork as f,b2_data as data
import torch as t,sys
ROOT=b.HOME/"paid"
ROOT.mkdir(exist_ok=True)
def basepath(tag,i,model):
    if model in ("avg","point","robust"):return live.path(tag,model,12,i)
    return update.path(tag,i,update.name(model,"avg",8,0,0))
def readbase(tag,i,model):
    with np.load(basepath(tag,i,model))as q:
        if model in ("avg","point","robust"):
            np.testing.assert_array_equal(q["sig"],live.sig(tag,i,model,12))
        else:np.testing.assert_array_equal(q["sig"],update.sig(tag,i,update.name(model,"avg",8,0,0),model,data.SEEDS))
        return {k:q[k]for k in ("truth","fine","base","moves")}
def src():return [*prep.src(),*update.source(),sha(Path(__file__))]
def sig(tag,i,model):
    return np.array([*src(),*prep.sig(tag,i),sha(prep.path(tag,i)),sha(basepath(tag,i,model)),model])
def path(tag,i,model):return ROOT/f"{tag}_{i:05d}_{model}.npz"
def prepare(tag,i,model):
    with np.load(prep.path(tag,i)) as v:
        np.testing.assert_array_equal(v['sig'],prep.sig(tag,i))
        codes=v['picked'];loc=v['initial'];cmd=v['command']
    n,lenopt=codes.shape
    uniq,pick,inverse=np.unique((codes+np.arange(n)[:,None]*100).ravel(),return_index=True,return_inverse=True)
    rows=pick//lenopt;arm=pick%lenopt
    take=np.flatnonzero(uniq%100>0)
    dt=rows[take];at=arm[take]
    d,z,c,sd,eps,step,old=f.inputs(tag,i)
    altered=c[dt].copy();altered[:,12:24]=cmd[dt,at]
    check(np.allclose(altered[:,:12],c[dt,:12]) and np.allclose(altered[:,24:],c[dt,24:]),"duration")
    pack=(d[dt],z[dt],altered,sd[dt],eps[dt],step[dt],loc[dt,at])
    raw=readbase(tag,i,model)
    actual={k:x[rows].copy()for k,x in raw.items()}
    # Execute the original *task* command tape after the altered calibration. A diagnostic only.
    delta=np.array([0.,-1.,1.,-2.,2.])[raw["moves"][dt]]*step[dt,None].astype('f')
    hold=b.run(d[dt],z[dt],altered,delta[:,None].repeat(2,2),sub=4)[2][:,0]
    reset=d[dt,12]<.5
    np.testing.assert_allclose(hold[reset,:6],raw["truth"][dt[reset],:6],rtol=1.e-8,atol=1.e-7)
    actual["held"]=actual["truth"].copy()
    actual["held"][take]=hold
    def collect(result):
        for k in ("truth","fine","base","moves"):actual[k][take]=result[k]
        out={k:v[inverse].reshape(n,lenopt,-1)for k,v in actual.items()}
        for k in raw:np.testing.assert_array_equal(out[k][:,0],raw[k])
        save(path(tag,i,model),sig=sig(tag,i,model),**out,picked=codes,changed_trajectories=len(dt))
    return pack,collect
@t.inference_mode()
def run(tag,model,start,end,stride,combine,chunk):
    verify();update.m.base.old.setup(4101,.18)
    check(tag in ("dev","cal") and 0<=start<end<=b.SPLITS[tag][1] and stride%32==0,"development")
    sensor=model not in ("avg","point","robust")
    networks=update.load(model,data.SEEDS) if sensor else []
    jobs=[]
    for i in range(start,end,stride):
        target=path(tag,i,model)
        if target.exists():
            with np.load(target)as v:np.testing.assert_array_equal(v["sig"],sig(tag,i,model))
        else:jobs.append(i)
    tic=time.monotonic()
    for j in range(0,len(jobs),combine):
        items=jobs[j:j+combine]
        lines=[prepare(tag,i,model) for i in items]
        batch=[np.concatenate(a)for a in zip(*[row[0]for row in lines])]
        n=len(batch[0])
        splits=np.array_split(np.arange(n),max(1,int(np.ceil(n/chunk))))
        partial=[]
        for sl in splits:
            inputs=tuple(x[sl]for x in batch)
            policy=update.Update(model,networks,8,"avg",False) if sensor else live.choose
            result=live.live(inputs,model,policy=policy)
            partial.append({k:result[k]for k in ("truth","fine","base","moves")})
        complete={k:np.concatenate([v[k]for v in partial])for k in partial[0]}
        pos=0
        for xx,callback in lines:
            count=len(xx[0])
            callback({k:arr[pos:pos+count]for k,arr in complete.items()})
            pos+=count
        check(pos==n,"scatter")
        print(tag,model,items,n,len(splits),round(time.monotonic()-tic,1),t.cuda.max_memory_allocated()//2**20,flush=True)
if __name__=="__main__":run(*sys.argv[1:3],*map(int,sys.argv[3:]))
