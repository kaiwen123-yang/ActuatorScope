"""Same lock-and-score protocol as TD. Post projection is on the raw ensemble, before any fee residual."""
import mx_tdcheck as td
from mx_tkfit import (KF,DIR,Task,dep,verify,result,models,paths,MODES,Closed,setup,Path,os,sys,torch,np,json,export)
from mx_yadirect import bound
from tk_order import states,unit
from td_twin import physical
from td_data import construct,KEYS,dataset
from mx_tgbase import plans,link,POP
from mx_tgref import get
from mx_tdfit import FIT,CAL
from scipy.stats import binomtest
METHODS=("paired","nofee","post","post_keep",*MODES)
INS=("hist","base","learn","past","prefix","kernel","gradient","physical")
UNION=(*td.VARIANTS,*MODES)
FRAME=bound(td.score_pred,VARIANTS=UNION)
CORE=bound(td.predict,VARIANTS=UNION,models=models,score_pred=FRAME)
def predict(x,actions,k,dev="cpu",bank=None,checks=False,batch=15):
    if k in td.VARIANTS:return td.predict(x,actions,k,dev,bank,checks,batch)
    if k in MODES:return CORE(x,actions,k,dev,bank,checks,batch)
    assert k in ("post","post_keep")
    y,g=td.predict(x,actions,"paired",dev,bank,False,batch)
    data={k:torch.from_numpy(v)for k,v in y.items()}
    # Averaging the ensemble predicted scores must be distinguished from integrating the averaged wave.
    r=states(data,torch.from_numpy(x["prefix"]).float(),torch.from_numpy(x["past"]).float())
    if k=="post_keep":r["fee"]=r["power"]+data["fee"]-data["power"]
    return {k:v.numpy()for k,v in r.items()},g
grade_cal=bound(td.grade_cal,EXTENDED=METHODS,VARIANTS=UNION,predict=predict)
forecast=bound(td.forecast,EXTENDED=METHODS,VARIANTS=UNION,predict=predict)
grade_dev=bound(td.grade_dev,EXTENDED=METHODS,VARIANTS=UNION)
def transfer(out):
    # A new prefix starts at k=0 and a new measurement is consumed at every clock.
    labels=("prior","paired","single","direct","cone","dispersion","nodual")
    banks={k:(models(k)if k in MODES else td.models(k))for k in labels if k!="prior"}
    rows=[];fresh=[]
    for r,i in POP:
        h=plans(r,i,("hist",))["hist"]
        assert h.shape==(6,25,178)
        values={"prior":h[...,53:66]}
        with torch.no_grad():
            q=torch.as_tensor(h,dtype=torch.float32)
            for k,nets in banks.items():
                v=[]
                for m in nets:
                    a=((q-m.n_h0)/m.n_h1).clamp(-10.,10.)
                    stem=m.encoder(a);mem=m.history(stem)[0]
                    state=m.state(torch.cat([stem,mem],-1))
                    val=q[...,53:66]+state*m.n_s
                    v.append(val.numpy())
                values[k]=np.mean(v,0)
        # No call to the solver, only after the predicted states have been assembled.
        truth=get(r,i)["truth"].reshape(3,2,2,64,13)
        assert np.array_equal(truth[:,0,:,:25],truth[:,1,:,:25])
        y=truth[:,0,:,:25].reshape(6,25,13)
        for k,x in values.items():
            for name,sl in (("cut",slice(24,25)),("pre",slice(0,25)),("touch",slice(8,20))):
                e=abs(x[:,sl]-y[:,sl])*1000.
                rows.append(dict(root=r,parent=i,method=k,window=name,force_mN=e[:,:,0].mean(),
                    v_mrad_s=e[:,:,1:7].mean(),torque_mNm=e[:,:,7:13].mean(),shaft1_mNm=e[:,:,7].mean()))
    keys=("force_mN","v_mrad_s","torque_mNm","shaft1_mNm")
    agg=[];paired=[]
    for window in ("cut","pre","touch"):
        table={k:np.array([[v[f]for f in keys]for v in rows if v["method"]==k and v["window"]==window])for k in labels}
        rng=np.random.default_rng(84938)
        for k,v in table.items():
            agg.append(dict(method=k,window=window,n=len(v),**dict(zip(keys,v.mean(0)))))
            if k=="prior":continue
            for ref in ("prior","paired"):
                if k==ref:continue
                d=table[ref]-v;dt=np.zeros((6000,len(keys)))
                for z in range(0,len(POP),72):
                    u=d[z:z+72];dt+=u[rng.integers(72,size=(6000,72))].mean(1)/4.
                for j,key in enumerate(keys):
                    lo,hi=np.quantile(dt[:,j],[.025,.975])
                    paired.append(dict(method=k,reference=ref,window=window,n=len(v),metric=key,
                        lower=int((d[:,j]>0.).sum()),gain=d[:,j].mean(),lo=lo,hi=hi))
    for file,vals in (("metrics",agg),("state",rows),("paired",paired)):export(out/(file+".csv"),vals)
    result(dict(n=len(POP),rows=len(rows),matching=True))
def plan():
    old=td.plan()
    f=tuple(dict.fromkeys(KF+("mx_tkcheck.py","mx_tkfit.py","mx_tdcheck.py","mx_tgbase.py","mx_tgref.py",
             "mx_yadirect.py",DIR/"tkfit/summary/done.json",*(p/"done.json"for k in MODES for p in paths(k)))))
    ref={k:Task("mx_tkcheck.py",v.args,v.deps,files=tuple(dict.fromkeys(f+v.files)))for k,v in old.items()}
    return ref
def main():
    setup(84899)
    out=Path(os.environ["MX_OUT"])
    dict(cal=grade_cal,forecast=forecast,dev=grade_dev,transfer=transfer)[sys.argv[1]](out)
if __name__=="__main__":main()
