"""Matched recurrent parameter priors, with the same time samples, simulations, selected mechanisms and updates as TR."""
from mx_trfit import (SOURCE,SEEDS,inputs,DIR,TOP,Task,verify,dep,result,export,Path,np,json,os,sys,seed,torch,key)
from mx_trfit import train as engine
from tu_belief import KINDS,Belief,get_data
from mx_yadirect import bound
NAMES=("cost","current_raw","next_raw","cross_raw","coordinates","sign_raw","gradient")
train=bound(engine,Mechanism=Belief,NAMES=NAMES)
FILES=SOURCE+("mx_trfit.py","mx_tulabel.py","tu_belief.py","mx_tufit.py","mx_yadirect.py",
        TOP/"experiments/r39/tu_design.md",TOP/"experiments/r39/tu_model.md",
        DIR/"trgrade/summary/done.json",DIR/"trfit/normalize/done.json",DIR/"tulabel/summary/done.json")
def norm():
    with np.load(verify(DIR/"trfit/normalize")/"mixed.npz")as f:return dict(f)
def paths(k):return [DIR/"tufit"/key(k,s) for s in SEEDS]
def models(k,dev="cpu"):
    tables=norm();bundle=[]
    for p in paths(k):
        m=Belief(k,tables)
        m.load_state_dict(torch.load(verify(p)/"belief.pt",map_location="cpu",weights_only=True))
        bundle.append(m.eval().requires_grad_(False).to(dev))
    return bundle
def plan():
    f=FILES+inputs("fit")
    q={key(k,s):Task("mx_tufit.py",(k,s),files=f,gpu=12500)for s in SEEDS for k in KINDS}
    q["summary"]=Task("mx_tufit.py",("summary",),tuple(q));return q
def test():
    data=get_data("fit",2);z=norm()
    for k in ("state","plain","direct","fused","point","uncross","latent","separate"):
        a=train(k,SEEDS[0],data,z,None,steps=10)
        assert np.isfinite(a["cost"]);print(k,a["parameters"],round(a["cost"],4))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        a=[json.loads((dep(key(m,s))/"result.json").read_text())for s in SEEDS for m in KINDS]
        assert len({q["setting_order"]for q in a})==len(SEEDS)and len({q["parent_order"]for q in a})==len(SEEDS)
        export(out/"fit.csv",a)
        result(dict(fits=len(a),steps=sum(int(q["steps"])for q in a)))
    else:result(train(k,int(sys.argv[2]),get_data("fit"),norm(),out))
