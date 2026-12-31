"""Build signed, separated tensors. The next graph may read fitting labels only."""
from yn_error import *
def plan():
    q={}
    for k,(_,n)in GROUP.items():
        f=FEATURES+("mx_ynbasis.py",)+sources(k)+tuple(DIR/"yaports"/key(k,i)/"done.json"for i in range(0,n,4))
        q[k]=Task("mx_ynbasis.py",(k,),files=f)
    q["summary"]=Task("mx_ynbasis.py",("summary",),tuple(q));return q
def run(k,out):
    d=features(k);assert all(np.isfinite(a).all()for a in d.values())
    np.savez(out/"features.npz",**d)
    y,gap=target(k,d);np.savez(out/"targets.npz",**y)
    z=y["t"];eig=np.linalg.eigvalsh(z)
    assert eig.min()>-1.e-10 and eig.sum(-1).max()<=1.+1.e-10
    result(dict(split=k,n=len(z),gap=gap,trace=float(eig.sum(-1).mean()),low=float(eig.min()),high=float(eig.max())))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        q=[json.loads((dep(k)/"result.json").read_text())for k in GROUP]
        export(out/"geometry.csv",q);result(dict(n=sum(a["n"]for a in q),gap=max(v["gap"]for v in q)))
    else:run(sys.argv[1],out)
