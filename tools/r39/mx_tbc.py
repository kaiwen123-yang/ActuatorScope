"""Separate the effect of broader training from incremental contact mechanics, in true self-fed control."""
from mx_tzcheck import (FILES,Task,DIR,TOP,verify,dep,result,export,Path,os,sys,np,json,seed,
     old,bound,original_setup,default_config,ramp,bundle as previous,masks,paired)
from mx_tbb import KIND,SEEDS,models,key
from tc_score import holm
ROOTS=(4970031,4970032)
POP=tuple((r,i)for r in ROOTS for i in range(96));BLOCK=4
MODES=("original","shift","early","preload","short","late")
SPEC=tuple((h,z)for z in range(len(MODES))for h in (0,1))
NAMES=("hold","observed","kinematic","mixed_physical","mixed_learned","mixed_direct","mixed_coupled",
        *("load_"+k for k in KIND))
TESTS=("load_physical","load_learned","load_direct","mixed_physical","load_coupled",
       "load_slope","load_hard","load_uncross","hold","observed")
F=FILES+("mx_tbc.py","mx_tbb.py","tbb_increment.py","mx_tba.py",DIR/"tbb/summary/done.json",
      TOP/"experiments/r39/tbc_plan.md",*(DIR/"tbb"/key(k,s)/"done.json"for k in KIND for s in SEEDS))
def config(r,i,j,h,shift,split):
    tr,p,g=default_config(r,i,j,h,bool(shift),split)
    u=np.arange(len(tr.e))
    if shift==2:tr.e[:,1]+=1.5*(ramp(u,50,250)-ramp(u,650,250))
    if shift==3:tr.e[:,1]+=1.25
    if shift==4:tr.e[:,1]+=1.8*(ramp(u,175,90)-ramp(u,560,100)+ramp(u,2030,105)-ramp(u,2290,130))
    if shift==5:tr.e[:,1]+=1.55*(ramp(u,2700,140)-ramp(u,3370,120))
    return tr,p,g
rollout=bound(old,setup=bound(original_setup,config=config))
def net(k):
    return models(k[5:])if k.startswith("load_")else previous(k)
def tag(r,i):return "f%d_%d"%(r,i)
def run(r,i,n=BLOCK,group="dev",names=NAMES):
    cases=[(r,k,h,z) for k in range(i,i+n) for h,z in SPEC]
    values=[];observed=[];peak=0.
    for name in names:
        y,e,g=rollout(cases,2,name,net(name),group,check=i==0)
        values.append(y);observed.append(e);peak=max(peak,g)
    return np.stack(values,1).reshape(n,len(SPEC),len(names),57),np.stack(observed,1).reshape(n,len(SPEC),len(names),3),dict(
            root=r,parent=i,calls=len(names)*len(cases),gap=peak)
def plan():
    d={tag(r,i):Task("mx_tbc.py",(r,i),files=F)for r,i in POP[::BLOCK]}
    d["summary"]=Task("mx_tbc.py",("summary",),tuple(d));return d
def grade(y,e,pop=POP):
    assert np.isfinite(y).all()and np.isfinite(e).all()
    roots,ind=np.array(pop).T
    scores=[];pairs=[];primary=[];raw=[]
    for k,s in (("normal",slice(None,4)),("adverse",slice(4,10)),("all",slice(None)),
                *((label,slice(2*u,2*u+2))for u,label in enumerate(MODES))):
        v=y[:,s];errors=e[:,s].mean(1)
        m=masks(v,v[:,:,:1])
        z={t:(q.any(1)if t in ("high","rejected")else q.all(1))for t,q in m.items()}
        z.update(error_N=errors[...,0],shaft_mNm=errors[...,2],speed_mrad=errors[...,1],window_N=v[...,1].mean(1),
                 all_N=v[...,0].mean(1),peak_N=v[...,2].mean(1),clip=(v[...,56]>0.).any(1))
        for j,name in enumerate(NAMES):
            row={}
            for col,q in z.items():
                a=q[:,j]
                row[col]=int(a.sum()) if a.dtype==bool else a.mean()
                if j<2 and col in ("error_N","shaft_mNm","speed_mrad"):row[col]=""
            scores.append(dict(setting=k,name=name,n=len(ind),**row))
            if name in ("load_incremental","load_physical","load_learned","mixed_physical","load_direct") and k in ("normal","adverse"):
                for u,(r,index)in enumerate(pop):
                    raw.append(dict(root=r,index=index,setting=k,name=name,force_N=z["error_N"][u,j],
                        tracking_N=z["window_N"][u,j],high=int(z["high"][u,j]),full=int(z["full"][u,j])))
        if k not in ("adverse","normal","all","late"):continue
        ref=NAMES.index("load_incremental")
        for test in TESTS:
            j=NAMES.index(test)
            for col in ("error_N","window_N","high","full","task","shaft_mNm"):
                if j<2 and col in ("error_N","shaft_mNm"):continue
                diff=z[col][:,j].astype(float)-z[col][:,ref]
                if col in ("full","task"):diff=-diff
                q=paired(diff,np.arange(len(pop)),roots,True)
                item=dict(setting=k,against=test,metric=col,**q)
                pairs.append(item)
                if k=="adverse"and col=="error_N"and test in TESTS[:4]:primary.append(item)
    assert len(primary)==4
    holm(primary)
    return dict(scores=scores,tests=pairs,parents=raw)
if __name__=="__main__":
    seed(93115);out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        y=[];e=[];c=[]
        for r,i in POP[::BLOCK]:
            p=dep(tag(r,i))
            with np.load(p/"outcomes.npz")as f:
                y.append(f["Y"]);e.append(f["E"])
            c.append(json.loads((p/"result.json").read_text()))
        for name,rows in grade(np.concatenate(y),np.concatenate(e)).items():export(out/(name+".csv"),rows)
        result(dict(root=ROOTS,n=len(POP),calls=sum(q["calls"]for q in c),max_gap=max(q["gap"]for q in c)))
    else:
        Y,E,r=run(*map(int,sys.argv[1:]));np.savez(out/"outcomes.npz",Y=Y,E=E);result(r)
