"""Calibration diagnostics only on the branch that actually generated the menu."""
from mx_zhfit import *
from mx_zhdata import recipe
from mx_flow import dep
from qx_stats import export
import json
CF=FF+("mx_zhcheck.py","qx_stats.py")+tuple(DIR/"zhfit"/tag(k,s)/"done.json"for k in KINDS for s in SEEDS)
def test(k,out):
    setup(58011)
    x,y=read("tune");m=load(k,"cuda")
    a=ranks(x,m,"cuda")
    choice=a["rank"];idx=np.arange(len(choice));b=np.array([recipe("tune",j)[1]for j in idx])
    selected=choice[idx,b]
    assert ((selected==0)|x["ok"][idx,b,selected]).all()
    both=y["both"][idx,b,selected];any0=y["any"][idx,b,selected]
    r=y["label"][:,:,:,2];p=a["p"][:,:,:,2];v=x["ok"]
    brier=(r*(1.-p)**2+(1.-r)*p**2)[v].mean()
    result(dict(model=k,parents=len(choice),nonzero=int((selected!=0).sum()),task=int(both[:,1].sum()),
            joint=int(both[:,2].sum()),large=int(both[:,4].sum()),over5=int(any0[:,3].sum()),Brier=float(brier)))
def plan():
    f=CF+sources("tune")
    jobs={k:Task("mx_zhcheck.py",(k,),files=f,gpu=4200)for k in KINDS}
    jobs["summary"]=Task("mx_zhcheck.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"]);k=sys.argv[1]
    if k=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text())for k in KINDS]
        h=[json.loads((verify(DIR/"zhfit"/tag(k,s))/"result.json").read_text())for k in KINDS for s in SEEDS]
        export(out/"tune.csv",rows);export(out/"fit.csv",h)
        result(dict(tune=96,fits=len(h),steps=sum(v["steps"]for v in h)))
    else:test(k,out)
