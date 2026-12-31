"""Seen cases only. Preserve early commands and change only the late update after t=24.
All counterfactual labels, including the already known bad cases, stay out of the selection code."""
from wn_balance import WIN,models,amendments,refine,coefficient,verify_trials,late0,combined_cost,feasible
from mx_wmtrial import (OPTIONS,GRID,tag,load_control,weigh,sw_sample,play,packseq,joint_contact,export,
      DIR,Task,verify,dep,result,Path,os,sys,json,np)
from zf_retract import repair,inspect
IDS=((4280031,28),(4280031,44),(4280031,45),(4280031,47),(4280031,57),(4280031,69),
      (4280032,27),(4280032,33),(4280032,71))
CORR=("old_contact","gain","updated","observed","maximum","triple","median","fifth_pred","fifth_only")
BASELINE=("hold","late_risk","early_alone","primary","task")
NAMES=BASELINE+CORR
F=WIN+("mx_wncase.py","zf_retract.py")
def source(r,i):
    return dict(np.load(verify(DIR/"wmtrial"/tag(r,i))/"planned.npz"))
def choices(s,r,i,m,w,n,prior,early,alpha,u,z):
    empty=np.zeros(12)
    if not u.any():
        return dict(z=np.stack([z]*len(CORR)),effects=np.zeros((4,12)),forces=np.zeros(4),
           errors=np.zeros((len(CORR),5)),initial=empty,final=empty)
    ctx,E,g,cmd=amendments(s,r,i,m,w,n,prior,early,alpha,u,z)
    mx=E.max(0)
    codes=[*E,mx,3.*mx,np.median(E,0),np.where(np.arange(12)==4,3.*mx,0.)]
    edits=[];stats=[]
    for item in codes:
        v,h=refine(ctx,u,z,item)
        edits.append(v);stats.append(h)
    # The pre-specified J5 comparison is a labelled post-hoc diagnostic for an old recurring case.
    v=z.copy()
    if z.any()and feasible(verify_trials(ctx,z[None]).max(1))[0]:
        for it in range(4):
            q,h=repair(ctx,v,inspect(ctx,v),(10,),.60)
            if np.max(abs(q+u[10:]))>.005001 or np.array_equal(q,v):break
            v=q
    edits.append(v);stats.append(np.zeros(5))
    edits=np.stack(edits)
    assert not edits[:,:5].any()and np.max(abs(edits+u[10:]))<=.005001
    actual=verify_trials(ctx,np.stack((z,edits[CORR.index("maximum")])))
    costs=combined_cost(ctx,actual,mx)
    return dict(z=edits,effects=E,forces=g,errors=stats,initial=costs[0],final=costs[1])
def lock(r,i,out):
    m,ws,n,reader,_,_,early,_,alpha=models()
    original=source(r,i);j=OPTIONS.index("primary")
    s=sw_sample(r,i)
    d=packseq([choices(s,r,i,m,w[0],n,reader,early,alpha,original["u"][h,j],original["z"][h,j])
               for h,w in enumerate(ws)])
    q=[OPTIONS.index(v)for v in BASELINE]
    u=np.concatenate((original["u"][:,q],np.repeat(original["u"][:,j:j+1],len(CORR),1)),1)
    d["z"]=np.concatenate((original["z"][:,q],d["z"]),1);d["u"]=u
    assert u.shape==(3,len(NAMES),49,6)and d["z"].shape==(3,len(NAMES),39,6)
    np.savez(out/"actions.npz",**d)
    result(dict(root=r,parent=i,trigger=int((abs(u[:,NAMES.index("primary")]).max((-2,-1))>1.e-10).sum()),policies=NAMES))
def play_all(r,i,d,reps,keys):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    values=[];calls=0
    for rep in reps:
        rows=[]
        for h,w in enumerate(ws):
            for sub in (2,4):
                memo={};row=[];u0={}
                for name in keys:
                    v=NAMES.index(name)
                    u=d["u"][h,v];z=d["z"][h,v]
                    key=u.tobytes(),z.tobytes()
                    if key not in memo:
                        y,cmd=play(s,m,w[0],r,i,u,z,sub,rep)
                        if not memo:common=cmd[:18]
                        np.testing.assert_array_equal(common,cmd[:18])
                        if key[0]in u0:np.testing.assert_array_equal(u0[key[0]],cmd[:30])
                        else:u0[key[0]]=cmd[:30]
                        memo[key]=y;calls+=1
                    row.append(memo[key])
                rows.append(row)
        values.append(rows)
    z=np.array(values)
    assert np.isfinite(z).all()
    return z,calls
def execute(r,i,out):
    d=dict(np.load(dep(tag(r,i))/"actions.npz"))
    v,count=play_all(r,i,d,(0,1),NAMES)
    y=v.reshape(2,3,2,len(NAMES),40).transpose(1,0,2,3,4).reshape(3,4,len(NAMES),40)
    q=verify(DIR/"wmtrial"/("x"+tag(r,i)))
    old=np.load(q/"scored.npz")["y"][:,:,[OPTIONS.index(k)for k in BASELINE]]
    gap=float(abs(y[:,:,:len(BASELINE)]-old).max())
    assert gap<1.e-8
    np.savez(out/"new.npz",y=y)
    result(dict(r=r,i=i,calls=count,checks=3*4*len(BASELINE),gap=gap))
def report(out):
    rows=[];m=[];prices=[];t=[];ids=[];den=0;solver_gap=0.;invalid=0;activated=0;increments=[]
    for r,i in GRID:
        k=tag(r,i);d=source(r,i)
        active=abs(d["u"][:,OPTIONS.index("primary")]).max((-2,-1))>1.e-10
        if not active.any():continue
        ids.append((r,i));den+=int(active.sum())
        P=dict(np.load(dep(k)/"actions.npz"));q=dep("x"+k);t.append(json.loads((q/"result.json").read_text()))
        y=np.load(q/"new.npz")["y"]
        original=y[:,:,0];base=original[:,:,None];v=joint_contact(y,base)
        J=NAMES.index("primary");ear=NAMES.index("early_alone")
        b=y[:,:,J];a=y[:,:,ear]
        inc=a[:,:,16:28]**2-original[:,:,16:28]**2
        correction=b[:,:,16:28]**2-a[:,:,16:28]**2
        whole=b[:,:,16:28]**2-original[:,:,16:28]**2
        increments.append(float(abs(inc+correction-whole).max()))
        for j,name in enumerate(NAMES):
            delta=y[:,:,j]-original
            move=(abs(P["z"][:,j]-P["z"][:,J]).max((-2,-1))>1.e-10)
            rows.append(dict(root=r,parent=i,method=name,cells=12,modified=int(move.sum()),
             task=int(v["task"][:,:,j].sum()),joint=int(v["joint"][:,:,j].sum()),
             large=int((v["joint"][:,:,j]&(-delta[...,1]>.01)).sum()),
             over5=int(v["over5"][:,:,j].sum()),mean_N=-delta[:,:,1].mean(),minimum_N=-delta[:,:,1].max(),
             fifth_avg_mA=1000.*delta[:,:,20].mean(),fifth_max_mA=1000.*delta[:,:,20].max(),
             fifth_up=int((delta[:,:,20]>1.e-7).sum()),others=int((np.delete(delta[:,:,16:],4,-1)>1.e-7).sum())))
        for j in np.flatnonzero(active):
            for channel in range(12):
                real=inc[j,:,channel].mean()*64./39.
                pred=P["effects"][j,:,channel]
                prices.append(dict(root=r,parent=i,history=j,channel=channel,initial=real,
                     late=correction[j,:,channel].mean()*64./39.,final=whole[j,:,channel].mean()*64./39.,
                     early=pred[0],gain=pred[1],updated=pred[2],observed=pred[3],
                     envelope=pred.max(),predicted_before=P["initial"][j,channel],predicted_after=P["final"][j,channel]))
        diag=P["errors"][active,:-1];solver_gap=max(solver_gap,float(diag[...,1].max()))
        invalid+=int((diag[...,0]!=0.).sum());activated+=int((diag[...,4]>0.).sum())
    assert tuple(ids)==IDS and den==21 and max(increments)<1.e-10
    summaries=[]
    for k in NAMES:
        sel=[q for q in rows if q["method"]==k]
        summaries.append(dict(method=k,n=len(sel),changed=sum(q["modified"]for q in sel),
             complete=sum(q["joint"]==12 for q in sel),all_large=sum(q["large"]==12 for q in sel),
             any_high=sum(q["over5"]>0 for q in sel),cells=len(sel)*12,
             joint=sum(q["joint"]for q in sel),large=sum(q["large"]for q in sel),
             mean_N=np.mean([q["mean_N"]for q in sel])))
    for name,entries in (("conditions",rows),("increments",prices),("overall",summaries)):
        export(out/(name+".csv"),entries)
    result(dict(screened=len(GRID),selected=len(IDS),acted=den,calls=sum(a["calls"]for a in t),
       replay=sum(a["checks"]for a in t),gap=max(a["gap"]for a in t),energy_gap=max(increments),
       max_program_error=solver_gap,solver_flags=invalid,solver_moves=activated))
def plan():
    q={}
    for r,i in IDS:
        k=tag(r,i)
        q[k]=Task("mx_wncase.py",("lock",r,i),files=WIN+(DIR/"wmtrial"/k/"done.json",))
        q["x"+k]=Task("mx_wncase.py",("test",r,i),(k,),files=(DIR/"wmtrial"/("x"+k)/"done.json",))
    q["summary"]=Task("mx_wncase.py",("summary",),tuple(q),
        files=tuple(DIR/"wmtrial"/tag(r,i)/"done.json"for r,i in GRID))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:dict(lock=lock,test=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
