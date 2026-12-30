"""Exploratory local operating points, fitted on the original independent calibration fold only.
Do not feed these thresholds back into either closed-loop policy or the frozen main evaluations.
"""
from mx_nrtrade import *
from mx_flow import verify_graph
AXSRC=SELECT_FILES+("mx_nrtrade.py","mx_nrjoint.py",DIR/"nrtrade/summary/done.json")
def estimate(y,valid,x,k):
    def counts(t):
        flag=x>t
        positive=(y>DRY)&valid;negative=(y<=DRY)&valid
        return np.array([(~flag&positive).sum()/positive.sum(),(flag&negative).sum()/negative.sum()])
    assert ((y>DRY)&valid).any()and ((y<=DRY)&valid).any()
    if k is None:return counts(.32)
    cuts=np.arange(1,199)*.005
    vals=np.stack([counts(t)for t in cuts])
    loss=np.max(vals/np.maximum(k,.02),axis=1)
    return float(cuts[np.argmin(loss)])
def calibrate_axis(out):
    setup(45100);d=load_data("cal");truth=changes(load_data("cal",True));valid=d["gain"][:,None,:]>0
    raw=pack([infer_all(d,j)for j in range(3)])
    p=raw["lh"].mean(0)[:,None];q=raw["parts"].mean(0)[:,None]
    cuts=[]
    for j in range(24):
        ref=estimate(truth[...,j],valid,p[...,j],None)
        cuts.append(estimate(truth[...,j],valid,q[...,j],ref))
    result(dict(root=4050012,thresholds=cuts))
def review_axis(out):
    cut=np.array(json.loads((dep("threshold")/"result.json").read_text())["thresholds"])
    rows=[];summary=[]
    for root in TEST:
        d=dict(np.load(verify(DIR/"nrtrade"/str(root))/"pred.npz"))
        v=labels(root)["y"][:,:,:,:,0]
        truth=v[...,16:40]-v[...,:1,16:40]
        active=d["valid"].transpose(1,0,2)[:,:,None,None,:,None]
        for name,field,b in (("lh","lh",.32),("global","parts",.32),("individual","parts",cut)):
            pred=d[field].transpose(1,0,2,3)[:,:,None,None] > b
            for group,idx in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2))):
                avg,q=rates_nr(pred[idx],truth[idx],active[idx])
                a,c,m,e=q.sum(0)
                summary.append(dict(root=root,group=group,method=name,n=len(idx),positive=int(a),miss=int(m),
                    other=int(c),alarm=int(e),parent_miss=avg[0],parent_alarm=avg[1],pooled_miss=avg[2],pooled_alarm=avg[3]))
            for i in range(6):
                j=np.arange(i,24,6)
                avg,q=rates_nr(pred[...,j],truth[...,j],active)
                a,c,m,e=q.sum(0)
                rows.append(dict(root=root,method=name,axis=i+1,positive=int(a),miss=int(m),
                    other=int(c),alarm=int(e),pooled_miss=avg[2],pooled_alarm=avg[3]))
    combined=[]
    for name in ("lh","global","individual"):
        for i in range(1,7):
            r=[q for q in rows if q["axis"]==i and q["method"]==name]
            a,b,m,e=[sum(t[k]for t in r)for k in ("positive","other","miss","alarm")]
            combined.append(dict(axis=i,method=name,positive=a,other=b,miss=m,alarm=e,miss_rate=m/a,alarm_rate=e/b))
    for file,v in (("scores",summary),("axes",rows),("pooled",combined)):export(out/(file+".csv"),v)
    result(dict(roots=TEST,channels=24,applied_to_controller=False))
def plan():
    verify_graph("nrtrade",True)
    return dict(threshold=Task("mx_nraxis.py",("fit",),files=AXSRC),
                summary=Task("mx_nraxis.py",("grade",),("threshold",)))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="fit":calibrate_axis(out)
    else:review_axis(out)
