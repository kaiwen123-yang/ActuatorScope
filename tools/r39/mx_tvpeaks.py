"""Locate overshoot extrema and the axes spending electromechanical budget before a later plan can act."""
from mx_tqplan import (F,POP,TOP,DIR,Task,SPEC,tag,verify,dep,export,result,Path,np,json,os,sys,ALL,plant)
from tq_control import system,material
from tm_program import score,masks
NAMES=("hold","neural_once","neural_twice","classic_twice","direct_twice")
GROUP=4
J=np.array([ALL.index(m)for m in NAMES])
def setup(r,i,h,den):
    tr,profile,g=material(r,i,"brake",h,"dev")
    return tr,profile,g,den
def physical(r,i,v,cmd):
    tr,pr,g,den=v
    sys=system(tr,pr,r,i,den)
    t=np.repeat(cmd,50,0)
    x=sys.step(t[:100],tr.e[:100]);sys.args[0][30:36]*=g
    return np.concatenate([x,sys.step(t[100:],tr.e[100:])])
def read(r,i,indices=range(8)):
    with np.load(verify(DIR/"tqplan"/tag(r,i))/"choice.npz")as f:d=dict(f)
    with np.load(verify(DIR/"tqexec"/tag(r,i))/"actual.npz")as f:y=f["y"][:,J,:]
    logs=[];errors=[];channels=[]
    for s in indices:
        h,rep,den=SPEC[s];entry=setup(r,i,h,den);tr=entry[0]
        v=np.stack([physical(r,i,entry,d["cmd"][s]+d["delta"][s,j])for j in J])
        costs=np.stack([score(tr,x,np.zeros(48))[:-1]for x in v])
        errors.append(float(abs(costs-y[s]).max()))
        assert np.array_equal(v[1,:1900],v[2,:1900])
        for a in v[1:]:assert np.array_equal(v[0,:1200],a[:1200])
        a=500+int(tr.case);b=1400+int(tr.case)
        axis=tr.target[a,:3]-tr.target[0,:3];axis/=np.linalg.norm(axis)
        z=(v[:,:,44:47]-tr.target[:,:3])@axis*1000.
        f=z[:,a:1400];t=-z[:,b:]
        k=a+f.argmax(1);l=b+t.argmax(1)
        val=f.max(1);other=t.max(1)
        y0=np.maximum(0.,np.maximum(val,other))
        when=np.where(y0>0.,np.where(val>other,k,l),-1)
        which=np.where(y0>0.,np.where(val>other,1,2),0)
        errors.append(float(abs(costs[:,4]-y0).max()))
        # A forced error before 1900 ms cannot be repaired by the second plan.
        unavoidable=np.maximum(np.maximum(0.,val),-z[:,b:1900].min(1) if b<1900 else -np.inf)
        note=np.stack([y0,when,which,val,k,other,l,unavoidable,
             np.full(len(val),a),costs[:,5],costs[:,1]],axis=1)
        logs.append(note)
        assert abs(unavoidable[1]-unavoidable[2])<1.e-11
        u=v[:,:,np.r_[24:30,32:38]]
        e=(u*u-u[:1]*u[:1])/2400.
        sums=np.stack([e[:,:1200].sum(1),e[:,1200:1900].sum(1),e[:,1900:].sum(1)],axis=1)
        assert np.max(abs(sums.sum(1)-(costs[:,6:18]**2-costs[:1,6:18]**2)))<1.e-10
        channels.append(sums)
    assert max(errors)<1.e-9
    plant.robot.cache_clear()
    return np.array(logs),np.stack(channels),y[list(indices)],max(errors)
def plan():
    files=F+("mx_tqexec.py","mx_tvpeaks.py","tt_columns.py",DIR/"ttcols/summary/done.json",
             TOP/"experiments/r39/tv_design.md")
    q={}
    for r,i in POP[::GROUP]:
        src=tuple(DIR/k/tag(r,l)/"done.json"for k in ("tqexec","tqplan")for l in range(i,i+GROUP))
        q[tag(r,i)]=Task("mx_tvpeaks.py",(r,i),files=files+src)
    q["summary"]=Task("mx_tvpeaks.py",("summary",),tuple(q))
    return q
def grade(out):
    v=[];gap=0.
    for r,i in POP[::GROUP]:
        p=dep(tag(r,i))
        with np.load(p/"peaks.npz")as f:v.append([f[k]for k in ("event","budget","y")])
        gap=max(gap,json.loads((p/"result.json").read_text())["gap"])
    x,w,y=map(np.concatenate,zip(*v))
    assert x.shape==(len(POP),8,len(NAMES),11)
    strict=masks(y,y[:,:,:1])["strict"].all(1)
    peak=x[:,:,:,0];stamp=x[:,:,:,1];cause=x[:,:,:,2]
    harm=peak>peak[:,:,:1]+1.e-7
    lost=x[:,:,:,7]>peak[:,:,:1]+1.e-7
    assert not np.any(lost&~harm)
    rows=[];budget=[];parents=[]
    for j,k in enumerate(NAMES):
        a=harm[:,:,j];p=cause[:,:,j];at=stamp[:,:,j];no=lost[:,:,j]
        cols=(y[:,:,j,2:30]-y[:,:,0,2:30]>1.e-7).any(1).sum(-1)
        only=(cols==1)&strict[:,j]&a.any(1)
        for l,(r,i)in enumerate(POP):
            parents.append(dict(root=r,subject=i,method=k,worse=int(a[l].any()),bound=int(no[l].any()),
               only=int(only[l]),which1=int((a[l]&(p[l]==1)).sum()),which2=int((a[l]&(p[l]==2)).sum()),
               mm=float((peak[l,:,j]-peak[l,:,0]).max())))
        for label,s in (("all",np.ones_like(a)),("increased",a),("sole",only[:,None]&a)):
            z=at[s];z=z[z>=0]
            quant=np.quantile(z,[.1,.5,.9])if len(z) else [""]*3
            rows.append(dict(method=k,section=label,parents=int(s.any(1).sum()),cells=int(s.sum()),
                 first=int((s&(p==1)).sum()),second=int((s&(p==2)).sum()),
                 none=int((s&(p==0)).sum()),switch=int((s&(p!=cause[:,:,0])).sum()),
                 before1900=int((s&(at>=0)&(at<1900)).sum()),blocked=int((s&no).any(1).sum()),
                 blocked_cells=int((s&no).sum()),max_mm=float((peak[:,:,j]-peak[:,:,0])[s].max())if s.any()else "",
                 p10=quant[0],p50=quant[1],p90=quant[2]))
        for l in range(12):
            z=w[:,:,j,:,l]
            assert not z[:,:,0].any()
            bad=y[:,:,j,6+l]-y[:,:,0,6+l]>1.e-7
            budget.append(dict(method=k,axis=1+l%6,metric="A2" if l<6 else "Nm2",
               increased=int(bad.any(1).sum()),cells=int(bad.sum()),prior_positive=int((bad&(z[:,:,1]>0.)).sum()),
               late_positive=int((bad&(z[:,:,2]>0.)).sum()),both_positive=int((bad&(z[:,:,1]>0.)&(z[:,:,2]>0.)).sum()),
               early_mean=float(z[:,:,1][bad].mean())if bad.any()else "",late_mean=float(z[:,:,2][bad].mean())if bad.any()else ""))
    export(out/"peaks.csv",rows);export(out/"budget.csv",budget);export(out/"parents.csv",parents)
    result(dict(parents=len(POP),signed=len(POP)*8*len(NAMES),max_delta=gap))
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":grade(out)
    else:
        r,i=map(int,sys.argv[1:]);z=[read(r,j)for j in range(i,i+GROUP)]
        a,b,c,h=zip(*z)
        np.savez(out/"peaks.npz",event=np.stack(a),budget=np.stack(b),y=np.stack(c))
        result(dict(gap=max(h),parent=i,root=r))
