"""Same training code and same three seeds. Add the complementary rejected actions for each training parent."""
from mx_ucnet import *
from mx_yadirect import bound
from mx_ukall import item
def mixed(jobs,phases=GRAPHS):
    v=[get(jobs,phases)]
    for j in jobs:
        p=verify(DIR/"ukall"/item(j//2*2))
        for kind,g in enumerate(phases):
            f=p/(g+str(j)+".npz")
            if not f.is_file():continue
            with np.load(f)as t:z=dict(t)
            d,_=pairs(verify(package(g,j)));r=z["reference"]
            assert (d["role"][r]==0).all()
            a={k:np.stack((d[k][r],z[k]),1)for k in ("high","pred","usim","uv","true","cmd")}
            a.update(subject=np.full(len(r),j),stage=np.full(len(r),kind),role=np.full(len(r),2),
              info=d["raw"][r],state=d["state"][r],h=d["h"][r],rep=d["rep"][r])
            v.append(a)
    a={k:np.concatenate([x[k]for x in v])for k in v[0]}
    assert (np.isin(a["subject"],jobs)).all()
    return a
def trained(k):
    if k!="complete":return bank(k)
    out=[]
    for s in SEEDS:
        p=verify(DIR/"ukfit"/key(k,s));net=Model()
        net.load_state_dict(torch.load(p/"weights.pt",map_location="cpu",weights_only=True))
        with np.load(p/"fit.npz")as z:out.append((net.eval(),z["mean"],z["sd"]))
    return k,out
KFILES=UF+("mx_ukall.py","mx_ukfit.py","mx_ucnet.py","mx_yadirect.py",TOP/"experiments/r39/uk_full.md",DIR/"ukall/summary/done.json")
def files(which):
    return tuple({*(package(g,j)/"done.json"for g in GRAPHS for j in which),*(DIR/"ukall"/item(i//2*2)/"done.json"for i in which)})
def plan():
    f=KFILES+tuple(sorted(files([j for j in range(144)if j%4<2])))
    q={key("complete",s):Task("mx_ukfit.py",(s,),files=f,gpu=3500)for s in SEEDS}
    q["summary"]=Task("mx_ukfit.py",("summary",),tuple(q));return q
def save(row):result(dict(row,kind="complete"))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(key("complete",s))/"result.json").read_text())for s in SEEDS]
        export(out/"training.csv",a);result(dict(runs=len(a),steps=sum(t["steps"]for t in a)))
    else:bound(train,get=mixed,result=save)("mixed",int(sys.argv[1]),out)
