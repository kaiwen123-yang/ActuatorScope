"""Seal histories using prior partial observation. No replay score or unseen interval peaks available."""
from yf_hidden import *
from mx_ycforecast import POP,ARMS,reader,task,packseq
from mx_ycscene import SOURCE
SIG=tuple(dict.fromkeys(F+SOURCE+("mx_yffit.py","mx_yfpredict.py","mx_ycforecast.py",DIR/"yffit/summary/done.json",
    DIR/"ycscene/summary/done.json")))
def resolve(k,h,models):
    if k=="packet":return ref(h)
    return predict(h,models,"cuda")
def run(k,out):
    setup(66241);models=load(k,"cuda");gaps=[];prem=[]
    def sign(t,h):
        z=resolve(k,h,models)
        a=resolve(k,h[:3,:1],models)
        diff=float(abs(z[:3,:1]-a).max());gaps.append(diff)
        assert np.isfinite(z).all()
        empirical=base(h)
        neutral=empirical.max(-2)+models[0][1]["shift"]
        np.savez(out/(t+".npz"),q=z,peak=z[...,1,:].max(-2),raw=empirical.max(-2),corrected=neutral)
        # In the filter and pointwise modes only, perturb all historical packets from index 12 onwards.
        if k in ("causal","instant"):
            new=h.copy();new[:,:,12:]*=.7
            prem.append(float(abs(resolve(k,new,models)[:,:,:12]-z[:,:,:12]).max()))
    for t in ("cal","dev"):sign(t,data(t))
    for v in ARMS:sign("s"+str(v),np.stack([reader(r,i,v,("h",))["h"]for r,i in POP]))
    assert max(gaps)<1.e-4 and max(prem,default=0.)<1.e-5,(gaps,prem)
    result(dict(kind=k,n=168,control=144,gap=max(gaps),earlier=max(prem,default=0.),checked=len(prem)))
def plan():
    f=SIG+sources("cal")+sources("dev")+tuple(DIR/"ycscene"/task(r,i,t)/"done.json"for t in ARMS for r,i in POP)
    q={k:Task("mx_yfpredict.py",(k,),files=f+tuple(DIR/"yffit"/name(k,j)/"done.json"for j in SEEDS),gpu=3000)for k in MODES}
    q["summary"]=Task("mx_yfpredict.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(k)/"result.json").read_text())for k in MODES]
        export(out/"checks.csv",a);result(dict(n=len(a),gap=max(v["gap"]for v in a),causal=max(v["earlier"]for v in a)))
    else:run(sys.argv[1],out)
