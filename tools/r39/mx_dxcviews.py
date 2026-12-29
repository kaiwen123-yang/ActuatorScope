"""Materialize the outputs of three fixed worlds on new paired histories, without touching their labels."""
from mx_dxcross import *
from dx_duonet import *
from dx_crossread import *

VIEW_FILES=UF+F_CROSS+("mx_dxcross.py","mx_dxduofit.py","dx_crossread.py","dx_duocpu.py",
       DIR/"dxduofit/summary/done.json",DIR/"dxcross/summary/done.json")

@torch.no_grad()
def frozen_readout(kind,net,features):
    if kind=="physical":return features["prior"],features["forecast"]
    d=flatten_data(tens(features,"cpu"))
    s,_,a,_=net(d)
    shape=features["signal"].shape[:3]
    return s.numpy().reshape(*shape,14),a.numpy().reshape(*shape,4,16)

def preview(split,kind,out):
    setup(PSEED[0])
    net=None if kind=="physical"else get_duo(kind,PSEED[0])
    inputs=[];ds=[];err=0.;goals=[]
    for n,job in enumerate(chunks_c(split)):
        path=verify(DIR/"dxcross"/job,False)
        with np.load(path/"legal.npz")as f:d=dict(f)
        s,a=frozen_readout(kind,net,d)
        x,v=encode_branch(s,a,d["signal"],d["tare"],d["act"])
        inputs.append(x)
        ds.append(v.astype("f"))
        goals.append(2.*d["act"][...,32])
        if n==0:
            for j in range(LEN_D):
                idx=(0,0,j)
                payload={k:q[idx]for k,q in d.items()}
                value=ContrastCPU("direct").read(payload,s[idx],a[idx])
                err=max(err,float(abs(v[idx]-value).max()))
    assert err<2.e-5
    fields=np.concatenate(inputs)
    direct=np.concatenate(ds)
    assert fields.shape[:-1]==direct.shape[:-2]and fields.shape[-1]==C_WIDTH
    assert np.isfinite(fields).all()and np.isfinite(direct).all()
    save(out/"features.npz",x=fields,direct=direct,target=np.concatenate(goals))
    result(dict(kind=kind,split=split,seed=PSEED[0],parity=err,parents=len(fields),width=C_WIDTH))

def plan():
    for k in ("dxduofit","dxcross"):verify_graph(k,True)
    jobs={f"{split}_{kind}":Task("mx_dxcviews.py",(split,kind),files=VIEW_FILES)
          for split in C_FOLDS for kind in FROZEN_B}
    jobs["summary"]=Task("mx_dxcviews.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1]
    if k=="summary":
        result({j:json.loads((dep(j)/"result.json").read_text())for j in json.loads(os.environ["MX_DEPS"])})
    else:preview(k,sys.argv[2],Path(os.environ["MX_OUT"]))
