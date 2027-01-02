from tbb_increment import KIND,build,dataset,GROUP,COUNT,tag
from mx_tzfit import SRC,SEEDS,train as engine,norm,DIR,TOP,Task,verify,dep,result,export,key,Path,np,json,sys,os,torch,seed
from mx_yadirect import bound
from mx_trfit import inputs
train=bound(engine,PadBelief=build)
FILES=SRC+("mx_tbb.py","tbb_increment.py","mx_tba.py","mx_tzmix.py","mx_yadirect.py",
     TOP/"experiments/r39/tbb_design.md",DIR/"tzdrive/summary/done.json",DIR/"tba/summary/done.json")
def models(k,dev="cpu"):
    a=[]
    for s in SEEDS:
        p=verify(DIR/"tbb"/key(k,s))
        m=build(k,norm());m.load_state_dict(torch.load(p/"state.pt",map_location="cpu",weights_only=True))
        a.append(m.eval().requires_grad_(False).to(dev))
    return a
def plan():
    f=FILES+inputs("fit")+tuple(DIR/g/tag(i)/"done.json"for i in range(0,COUNT,GROUP)for g in ("tba","tzdata"))
    q={key(k,s):Task("mx_tbb.py",(k,s),files=f,gpu=8500)for s in SEEDS for k in KIND}
    q["summary"]=Task("mx_tbb.py",("summary",),tuple(q));return q
def check():
    d=dataset(16)
    for k in KIND:
        r=train(k,SEEDS[0],d,None,11)
        print(k,r["parameters"],round(r["cost"],5))
    z=build("incremental",norm()).eval()
    h=[d[k][:4,1,1,0,0]for k in ("x","prior","physics")];role=torch.full((4,),2,dtype=torch.long)
    full=z(*h,role);old=None;r=[]
    for j in range(76):
        v=z(*[t[:,j:j+1]for t in h],role,old);old=v[2];r.append(v)
    gap=max(float(abs(full[k]-torch.cat([v[k]for v in r],1)).max().detach())for k in (0,1,3,4,5,6))
    assert gap<1.e-4;print("history",gap)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        a=[json.loads((dep(key(k,s))/"result.json").read_text())for k in KIND for s in SEEDS]
        assert len({v["order"]for v in a})==len(SEEDS)
        export(out/"training.csv",a)
        result(dict(runs=len(a),steps=sum(v["steps"]for v in a)))
    else:result(train(k,int(sys.argv[2]),dataset(),out))
