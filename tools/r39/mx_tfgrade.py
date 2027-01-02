"""Dense held-simulator evaluation after the third and fifth packet decisions were signed."""
from mx_tfissue import (RULES,MODES,SCALES,FI,job,parts,inputs,material,grid,noise,DENSE,torch,future,checksum,
        setup,ROOTS,COUNT,STEP,DIR,Task,verify,dep,export,result,np,Path,os,sys,json,which)
from mx_uaprice import bank,PRE,GROUP,parent_metrics
from scipy.stats import binomtest
ALL=("static",*RULES)
PAIRS=(("A","N"),("G","N"),("N","D"),("A","A_4"),("N","N_4"),("A","A_blind"),("N","N_blind"),
       ("A_blind","N_blind"),("A_4","N_4"))
SUB=("primary","extra","endpoints","interior","shift")
def evaluate(d,m,r,h,a,checks):
    n=len(m);w,e=noise(r,h,n)
    H,V=grid(d,w,DENSE)
    raw=bank(d["params"],PRE[d["old"]][:,None],w,DENSE)[2].cpu().numpy()
    b=raw[np.arange(n)[:,None],0,np.arange(32)[None],(d["old"]%7)[:,None],:3]
    cost=V.flatten(2,4).cpu().numpy();rows={}
    for num,s in enumerate(SCALES):
        L=H/s;cmd=a["cmd"][num].astype(int)
        assert m.reshape(n,-1)[np.arange(n)[:,None,None],cmd].all()
        pre=(L[:,:,0,0,None,:6]+e[...,:6]).flatten(1,2)
        four=(L[:,:,0,0,None,6:8]+e[...,6:8]).flatten(1,2)
        q=torch.as_tensor(cmd[:,:,:4]//49,device=H.device)
        obs=torch.stack([future(L,e,v,5)for v in q.unbind(-1)],2)
        assert [checksum(pre),checksum(four),checksum(obs)]==checks[num]
        for k,v in (("A","A_4"),("N","N_4"),("N","N_blind"),("A","A_blind"),("D","D_blind")):
            assert np.array_equal(cmd[...,RULES.index(k)]//49,cmd[...,RULES.index(v)]//49)
        raw=cost[np.arange(n)[:,None,None],np.repeat(np.arange(32),8)[None,:,None],cmd,:3]
        y=raw.transpose(0,2,1,3).reshape(n,len(RULES),32,8,3)
        Y=np.concatenate((np.broadcast_to(b[:,None,:,None],(n,1,32,8,3)),y),1)
        for g in SUB:
            I=GROUP[g];p=parent_metrics(Y,I);tag=str(num)+g
            for f in ("joint","loss_mrad","burden","over5","min_mrad","within","peak_gain","rms_gain"):
                rows[tag+f]=p[f]
            head=cmd.reshape(n,32,8,-1)[:,I]//49
            for left,right in PAIRS:
                mask=(head[...,RULES.index(left)]!=head[...,RULES.index(right)])
                rows[tag+left+right]=mask.sum((1,2))
            rows[tag+"expected"]=a["value"][num].reshape(n,32,8,3)[:,I].mean((1,2))
    return rows
def run(k,r,j,out):
    setup(84613);d=verify(DIR/"tfissue"/job(k,r,j))
    checks=json.loads((d/"result.json").read_text())["checks"]
    rows=[]
    for t,h in enumerate(range(j,j+4*STEP,STEP)):
        with np.load(d/(which(r,h)+".npz"))as a:
            rows.append(evaluate(*material(r,j,h),r,h,a,checks[t]))
    np.savez(out/"score.npz",**{k:np.concatenate([a[k]for a in rows])for k in rows[0]})
    result(dict(root=r,start=j,n=4*STEP,peak=torch.cuda.max_memory_allocated()/1.e6))
def ci(x):
    g=np.random.default_rng(84656);r=np.zeros(8000)
    for j in (0,COUNT):
        v=x[j:j+COUNT]
        for i in range(0,len(r),125):
            r[i:i+125]+=.5*v[g.integers(0,COUNT,size=(125,COUNT))].mean(1)
    return np.quantile(r,[.0125,.9875])
def score(out):
    scores=[];dif=[];cross=[];data={}
    for k in MODES:
        a=[dict(np.load(dep(job(t,r,j))/"score.npz"))for t,r,j in parts()if t==k]
        d={f:np.concatenate([v[f]for v in a])for f in a[0]};data[k]=d
        for l,s in enumerate(SCALES):
            for g in SUB:
                for panel,I in (("all",slice(None)),(str(ROOTS[0]),slice(None,COUNT)),(str(ROOTS[1]),slice(COUNT,None))):
                    def v(name):return d[str(l)+g+name][I]
                    desc=dict(model=k,noise=s,group=g,panel=panel,n=len(v("joint")))
                    for a,name in enumerate(ALL):
                        scores.append(dict(**desc,method=name,loss_mrad=v("loss_mrad")[:,a].mean(),
                             worst_mrad=v("min_mrad")[:,a].min(),rms_gain_Nm=v("rms_gain")[:,a].mean(),
                             peak_gain_Nm=v("peak_gain")[:,a].mean(),
                             **{q:int(v(q)[:,a].sum())for q in ("joint","burden","within","over5")}))
                    for left,right in PAIRS:
                        i,j=map(ALL.index,(left,right))
                        y=v("loss_mrad")[:,j]-v("loss_mrad")[:,i]
                        t=v(left+right);gate=g=="primary"and panel=="all"
                        lo,hi=ci(y)if gate else ("","")
                        a=int((y>1.e-10).sum());b=int((y< -1.e-10).sum())
                        dif.append(dict(**desc,left=left,right=right,net_mrad=y.mean(),lo=lo,hi=hi,
                            improved=a,worse=b,changes=int(t.sum()),affected=int((t>0).sum()),
                            joint_added=int((v("joint")[:,i]&~v("joint")[:,j]).sum()),
                            joint_lost=int((~v("joint")[:,i]&v("joint")[:,j]).sum()),
                            expected=v("expected")[:,1].mean()if left=="A" and right=="N"else "",
                            sign_p=binomtest(a,a+b).pvalue if a+b else 1.))
    for l,s in enumerate(SCALES):
        for j,nm in enumerate(ALL):
            name=str(l)+"primaryloss_mrad"
            y=data["grid27"][name][:,j]-data["cloud36"][name][:,j]
            lo,hi=ci(y)
            cross.append(dict(noise=s,method=nm,n=len(y),improvement_mrad=y.mean(),lo=lo,hi=hi))
            if not j:assert not y.any()
    for name,rows in (("scores",scores),("effects",dif),("supports",cross)):export(out/(name+".csv"),rows)
    result(dict(n=COUNT*2,controls=len(ALL),profiles=len(MODES),streams=256,logical=COUNT*2*len(ALL)*len(MODES)*2*256))
def plan():
    f=FI+("mx_tfgrade.py","mx_wfgrade.py","mx_wlgrade.py",DIR/"tfissue/summary/done.json")
    q={job(k,r,j):Task("mx_tfgrade.py",(k,r,j),files=f+inputs(r,j)+(DIR/"tfissue"/job(k,r,j)/"done.json",),gpu=8400)
       for k,r,j in parts()}
    q["summary"]=Task("mx_tfgrade.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":score(out)
    else:run(sys.argv[1],*map(int,sys.argv[2:]),out)
