"""Prospective replication on later development seeds. No update or refit."""
import mx_ofbranch as generation
from mx_ofjudge import *
LOCK={"checkA":4060041,"checkB":4060042}
H_FILES=J_SIG+("mx_ofjudge.py",DIR/"ofjudge/summary/done.json")
def keys(k):return tuple(f"{k}_{i}"for i in range(0,72,6))
def load_future(name,truth=False,external=True):
    data=[]
    for k in keys(name):
        p=verify(DIR/"ofhold"/k)if external else dep(k)
        with np.load(p/("truth.npz"if truth else"legal.npz"))as z:data.append(dict(z))
    return {k:np.concatenate([a[k]for a in data])for k in data[0]}
def seal(k,out):
    setup(46200);d=load_future(k,False,False)
    p=predict_w(d,[read_net("drive",s)for s in WSEED])
    lh=forecast(d,"lh")
    save(out/"pred.npz",lh=lh,blend=.75*forecast(d,"motor")+.25*lh,
         drive=statistic(p["prob"]),amount=p["amount"],dist=p["prob"],valid=d["gain"]>0.)
    result(dict(root=LOCK[k],n=len(d["gain"]),gap=max(json.loads((dep(j)/"result.json").read_text())["gap"]for j in keys(k)),
           trials=sum(json.loads((dep(j)/"result.json").read_text())["executed"]for j in keys(k))))
def plan():
    verify_graph("ofjudge",True)
    jobs={f"{part}_{i}":Task("mx_ofhold.py",(part,i),files=H_FILES)for i in range(0,72,6)for part in LOCK}
    for k in LOCK:jobs[k]=Task("mx_ofhold.py",("predict",k),keys(k))
    jobs["summary"]=Task("mx_ofhold.py",("summary",),tuple(LOCK))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":result({a:json.loads((dep(a)/"result.json").read_text())for a in LOCK})
    elif k=="predict":seal(sys.argv[2],out)
    else:
        generation.SETS[k]=(LOCK[k],72)
        generation.work(k,int(sys.argv[2]),out)
