"""Frozen forecast transfer to the changed closed-loop menu, with no retuning on control systems."""
from mx_ofsummary import *
from mx_nrtest import per_parent,aggregate,HEADS
from of_response import physical
SRC_TRANSFER=SC_FILES+("mx_ofsummary.py","mx_nrtest.py",DIR/"ofsummary/summary/done.json")
MODELS_T=("drive","budget","recurrent","repeat","joint","blend","lh")
def batch(r,i,out):
    setup(46200);a=[];b=[];sealed=[]
    for j in range(i,i+6):
        with np.load(verify(DIR/"ofmenu"/cid(r,j))/"legal.npz")as z:a.append(dict(z))
        with np.load(verify(DIR/"ofcontrol"/cid(r,j))/"eval.npz")as z:b.append(z["y"])
        sealed.append(decision(r,j))
    d={k:np.concatenate([v[k]for v in a])for k in a[0]}
    y=np.concatenate(b);truth=y[...,16:40]-y[:,:,:1,16:40]
    p=pack(sealed);risk=p["risk"].reshape(18,len(OPTIONS),24)
    pred={"lh":forecast(d,"lh"),"drive":risk,"budget":risk}
    pred["blend"]=.75*forecast(d,"motor")+.25*pred["lh"]
    amounts=dict(physics=physical(d),drive=p["pred"].reshape(18,len(OPTIONS),24,3)[...,1])
    cuts=json.loads((verify(DIR/"ofcompare/summary")/"result.json").read_text())["cuts"]
    for k in ("recurrent","repeat","joint"):
        packet=estimate(d,[restore(k,s)for s in OF_SEEDS])if k=="joint"else predict_w(d,[read_net(k,s)for s in WSEED])
        pred[k]=statistic(packet["prob"]);amounts[k]=packet["amount"][...,1]
    limit=np.asarray(json.loads((verify(DIR/"offit/summary")/"result.json").read_text())["cut"])
    chosen=np.zeros_like(d["gain"],bool);chosen[:,DEPLOY]=True;chosen&=d["gain"]>0.
    energized=abs(d["feedback"]).max(-1)>1.e-12
    z={}
    for key,valid in (("menu",chosen),("gain",chosen&energized),("full",chosen&(np.arange(len(OPTIONS))==OPTIONS.index("full")))):
        active=valid[:,None,:,None];large=(truth>limit)&active
        for k in MODELS_T:
            alarm=pred[k]>np.array(cuts[k])
            score=per_parent(alarm,truth,valid)
            t=np.column_stack((score,large.sum((1,2,3)),(large&~alarm[:,None]).sum((1,2,3))))
            z[key+"_"+k]=t.reshape(6,3,-1).sum(1)
        for k,v in amounts.items():
            fields=[]
            for j in range(4):
                sl=slice(j*6,6*j+6);delta=truth[...,sl];predicted=v[:,None,:,sl]
                m=(abs(delta)>limit[sl])&active
                fields.extend((m.sum((1,2,3)),(abs(delta-predicted)*m).sum((1,2,3)),
                              ((np.sign(delta)!=np.sign(predicted))&m).sum((1,2,3))))
            z["mag_"+key+"_"+k]=np.column_stack(fields).reshape(6,3,-1).sum(1)
    save(out/"counts.npz",**z);result(dict(group=r,i=i))
def collect_transfer(out):
    rows=[];mag=[]
    for r in CPARENTS:
        sets=[dict(np.load(dep(bid(r,i))/"counts.npz"))for i in range(0,72,6)]
        t={k:np.concatenate([a[k]for a in sets])for k in sets[0]}
        for key in ("menu","gain","full"):
            for k in MODELS_T:
                x=t[key+"_"+k];a=x.sum(0);valid=(x[:,0]>0)&(x[:,1]>0)
                q=aggregate(x[:,:12])
                rows.append(dict(root=r,subset=key,model=k,n=len(x),both=int(valid.sum()),**dict(zip(HEADS,q)),
                   up=int(a[0]),other=int(a[1]),miss=int(a[2]),alarm=int(a[3]),big=int(a[-2]),miss_big=int(a[-1])))
            for k in ("physics","drive","recurrent","repeat","joint"):
                ar=t["mag_"+key+"_"+k].sum(0).reshape(4,3)
                for j,(n,e,u)in enumerate(ar):
                    mag.append(dict(root=r,subset=key,model=k,channel=HEADS[4+j],n=int(n),
                                    mae=e/n if n else"",wrong=int(u)))
    export(out/"rates.csv",rows);export(out/"error.csv",mag)
    result(dict(groups=CPARENTS,n=144,eligible=DEPLOY,sub=(2,4),futures=2,initializations=3))
def plan():
    verify_graph("ofsummary",True)
    jobs={bid(r,i):Task("mx_oftransfer.py",(r,i),files=SRC_TRANSFER)for r in CPARENTS for i in range(0,72,6)}
    jobs["summary"]=Task("mx_oftransfer.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":collect_transfer(out)
    else:batch(int(sys.argv[1]),int(sys.argv[2]),out)
