"""Neural forecast of the operating point and nuisance interventions, with exactly the same 25-packet prefix."""
from mx_yhscene import (POP,ROOTS,S,history,tag,FIELDS,DIR,verify,dep,result,Task,os,np,sys,json,Path,export,packseq,
     sw_sample,plant)
from mx_ybfit import pack,load,predict,setup,matrix
from mx_ybpredict import F0,params
from mx_ydfit import load_event
from mx_ydpredict import training_assets
from mx_ycplan import initialize,collect,record
from ya_kin import info
from wt_center import detached,project
from zk_forecast import sim,controls,noise
from dx_hnoise import draw_scenarios
RATES=("joint","wide","recurrent","event","strong")
FH=tuple(dict.fromkeys(S+F0+("mx_yhseries.py","mx_yhscene.py","mx_ycplan.py","mx_ydpredict.py","mx_ydfit.py","yd_event.py",
    "mx_ybpredict.py","yb_model.py","dx_hnoise.py","ya_kin.py","wt_center.py",DIR/"yhscene/summary/done.json",DIR/"ydpredict/summary/done.json",
    *(f for k in RATES for f in (training_assets(k)if k in ("event","strong")else params(k))))))
def loadnets():return {k:(load_event(k)if k in ("event","strong")else load(k))for k in RATES}
def streams(x,models):
    d={k:x[k][None]for k in FIELDS}
    d["W"]=x["K"][None]
    inputs=pack(d,x["X"][None],x["K"][None])
    b={}
    for k,m in models.items():
        v=predict(inputs,m);b[k]=dict(G=v["G"][0],votes=v["votes"][0].transpose(1,0,2,3),prob=v["prob"][0])
        if k in ("joint","wide","event"):
            b[k].update(M=v["W"][0,:,:,49:],z=v["z"][0],J=v["W"][0,:,:,30:43])
    return b
def stress(v,k,sign):
    p,m,c,co,goal,last,state=v["args"]
    p=p.copy();m=m.copy();state=state.copy()
    if k==0:p[30:36]*=1.+.06*sign
    if k==1:
        p[109:115]*=1.+sign*.10;p[115:121]*=1.+sign*.22;p[121:127]+=sign*.04*(p[115:121]>0.)
    if k==2:
        m[0]+=sign*.00009;m[1]*=1.+sign*.12;m[2]*=1.+sign*.12
    if k==3:
        p[30:36]*=1.+sign*.05*np.array([1.,-1.,1.,1.,-1.,1.])
        p[115:121]*=1.+sign*.22*np.array([-1.,1.,1.,-1.,1.,-1.])
        m[0]+=sign*.00014;m[1]*=1.-sign*.12
    if k==4:
        p[115:121]*=1.-sign*.12
        p[-1]=0.
    return dict(v,args=(p,m,c,co,goal,last,state))
def environment(v,x,anchor):
    u=x["X"][:,43:49]
    # Hold the direct intervention fixed, move only its predicted operating point.
    for scale in (.5,1.,1.5):
        yield detached(v,project(v,u+scale*(anchor-u)))
    for k in range(5):
        for sign in (-1,1):yield stress(v,k,sign)
    for delta in draw_scenarios(39,seed=66311,count=2)[1:]:yield noise(v,delta)
def build(v,x,anchor):
    waves=[];levels=[];derivatives=[]
    for j,w in enumerate(environment(v,x,anchor)):
        X,K,G,Y=info(w,x)
        derivatives.append(G)
        waves.append(X[:,30:43]);levels.append(Y)
        if j==1:np.testing.assert_allclose(X[:,43:49],project(v,anchor),atol=1.e-8,rtol=0.)
    assert len(waves)==17
    return dict(D=np.stack(derivatives),P=np.stack(waves),Y=np.stack(levels))
def generate(r,i,nets,models):
    d=history(r,i)
    m,weights,n=models
    s=sw_sample(r,i);b=streams(d,nets);rows=[]
    for j,w in enumerate(weights):
        x={k:q[j]for k,q in d.items()};a,h=collect(s,m,w[0],r,i,0)
        np.testing.assert_array_equal(h["cmd"],d["cmd"][j])
        v=record(a,h,n)[0]
        test=info(v,x,False)
        gap=float(abs(test-x["DG"][0]).max())
        assert gap<1.e-7
        u=b["joint"]["z"][j,:,43:49].astype(float)
        shift=float(np.sqrt(np.mean((u-x["X"][:,43:49])**2)))
        cp=v["args"][0]
        r0=build(v,x,u)
        rows.append(dict(**r0,anchor=shift,gap=gap,dead=cp[115:121].copy(),rate=cp[109:115].copy()))
    plant.robot.cache_clear()
    v=packseq(rows);v.update({k+"_"+f:q for k,val in b.items()for f,q in val.items()})
    assert all(np.isfinite(a).all()for a in v.values())
    return v
BATCH=3
def chunks():return list(range(0,len(POP),BATCH))
def key(j):return "b"+str(j)
def plan():
    q={key(j):Task("mx_yhseries.py",(j,),files=FH+tuple(DIR/"yhscene"/tag(r,i)/"done.json"for r,i in POP[j:j+BATCH]))for j in chunks()}
    q["summary"]=Task("mx_yhseries.py",("summary",),tuple(q));return q
def predictions(r,i):
    a=POP.index((r,i));j=a//BATCH*BATCH
    with np.load(verify(DIR/"yhseries"/key(j))/(tag(r,i)+".npz"))as z:return dict(z)
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(key(j))/"result.json").read_text())for j in chunks()]
        result(dict(n=len(POP),scenarios=17,profiles=len(POP)*3*17,chains=len(RATES),
           gap=max(v["gap"]for v in a),anchor_mrad=1000.*np.mean([v["shift"]for v in a])))
    else:
        setup(66312);models=initialize();nets=loadnets()
        j=int(sys.argv[1]);g=[];sh=[]
        for r,i in POP[j:j+BATCH]:
            x=generate(r,i,nets,models);g.append(x["gap"].max());sh.append(x["anchor"].mean())
            np.savez(out/(tag(r,i)+".npz"),**x)
        result(dict(j=j,gap=max(g),shift=np.mean(sh)))
