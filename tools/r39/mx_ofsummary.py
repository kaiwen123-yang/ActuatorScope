"""Strict intersections, conditional menu coverage, per-axis reasons and paired controls."""
from mx_ofcontrol import *
from scipy.stats import binomtest
SC_FILES=SCORE_FILES+("mx_ofcontrol.py",DIR/"ofcontrol/summary/done.json")
METHODS=(*OPTIONS,*POLICIES)
def gather(r):
    tt=[];pred=[]
    for i in range(72):
        p=verify(DIR/"ofcontrol"/cid(r,i))
        with np.load(p/"eval.npz")as a:tt.append({k:a[k]for k in ("y","picked","edit")})
        q=verify(DIR/"ofmenu"/cid(r,i))
        with np.load(q/"legal.npz")as a:pred.append({k:a[k]for k in ("gain","early","hyp")})
    t=pack(tt);d=pack(pred)
    choice=np.concatenate((np.broadcast_to(np.arange(len(OPTIONS)),(72,3,len(OPTIONS))),t["picked"]),-1)
    y=np.take_along_axis(t["y"],choice[:,:,None,:,None],3)
    assert y.shape==(72,3,4,len(METHODS),41)
    base=y[...,:1,:]
    flags=joint_contact(y[...,:40],base[...,:40])
    diff=y-base;gain=-diff[...,1]
    flags.update(slide=gain>.01,large=flags["joint"]&(gain>.01),task_large=flags["task"]&(gain>.01),
                 rms=(diff[...,16:28]<=DRY).all(-1),peak=(diff[...,28:40]<=DRY).all(-1),
                 effort=(diff[...,16:40]<=DRY).all(-1),gain5=(gain>.05*base[...,1])&flags["joint"])
    ok={k:v.all((1,2))for k,v in flags.items()if k not in ("burden","over5")}
    ok["over5"]=flags["over5"].any((1,2))
    return d,choice,y,diff,gain,flags,ok
def collect(out):
    rows=[];witness=[];bounds=[];cost=[];comparisons=[];risks=[];slot=METHODS.index
    for root in CPARENTS:
        d,choice,y,delta,gain,f,ok=gather(root)
        same=(d["hyp"]==d["early"]).all(1)
        for j,k in enumerate(METHODS):
            act=choice[:,:,j]
            all_gain=gain.min((1,2))[:,j]
            rows.append(dict(root=root,method=k,n=72,**{name:int(z[:,j].sum())for name,z in ok.items()},
                each=int(f["joint"][...,j].sum()),out_of=864,slide_mean_N=gain[...,j].mean(),slide_p50_N=np.median(all_gain),
                maximin_N=all_gain.max(),best_joint_N=all_gain[ok["joint"][:,j]].max()if ok["joint"][:,j].any()else"",
                full_mean_N=-delta[...,j,0].mean(),same_slot=int((act==act[:,:1]).all(1).sum())))
            for i in np.flatnonzero(ok["joint"][:,j]):
                witness.append(dict(root=root,parent=i,method=k,slots=" ".join(map(str,act[i])),
                    min_slide_N=all_gain[i],max_slide_N=gain[i,...,j].max(),min_full_N=-delta[i,...,j,0].max(),
                    max_rms_change=delta[i,...,j,16:28].max(),max_peak_change=delta[i,...,j,28:40].max(),
                    large=int(all_gain[i]>.01)))
            for q in range(24):
                v=delta[...,j,16+q];hit=v>DRY
                risks.append(dict(root=root,method=k,channel=q,parents=int(hit.any((1,2)).sum()),events=int(hit.sum()),
                    among_large_task=int((hit.any((1,2))&ok["task_large"][:,j]).sum()),worst=v.max()))
        for ids,tag in ((DEPLOY,"eligible"),(tuple(range(1,len(OPTIONS)-1)),"incl_ablations")):
            for name in ("force","slide","task","task_large","effort","joint","large"):
                z=f[name][...,list(ids)]
                constant=z.all((1,2)).any(-1)
                per_seed=z.all(2).any(-1).all(1)
                per_trial=z.any(-1).all((1,2))
                assert (constant<=per_seed).all()and (per_seed<=per_trial).all()
                bounds.append(dict(root=root,menu=tag,target=name,n=72,one_slot=int(constant.sum()),
                     per_seed=int(per_seed.sum()),per_trial=int(per_trial.sum()),
                     drive=int(ok[name][:,slot("drive")].sum()),missed=int((per_seed&~ok[name][:,slot("drive")]).sum())))
        for subset,ii in (("all",np.arange(72)),("unseen",np.flatnonzero(np.arange(72)%4>=2)),("updated",np.flatnonzero(~same))):
            for k in ("nr_smooth","full","masked","drive","recurrent","gain","blend"):
                j=slot(k)
                cost.append(dict(root=root,subset=subset,method=k,n=len(ii),joint=int(ok["joint"][ii,j].sum()),
                    large=int(ok["large"][ii,j].sum()),task=int(ok["task"][ii,j].sum()),
                    mean=gain[ii,...,j].mean()if len(ii)else""))
        for k,ref in [("full",q)for q in ("masked","no_pose","no_path","no_feedback","nr_smooth")]+[
                ("drive",q)for q in ("gain","blend","joint","recurrent","repeat","full","nr_smooth")]:
            for v in ("joint","large","task"):
                x=ok[v][:,slot(k)];z=ok[v][:,slot(ref)]
                a=int((x&~z).sum());b=int((z&~x).sum())
                comparisons.append(dict(root=root,method=k,ref=ref,target=v,n=72,won=a,lost=b,both=int((x&z).sum()),
                    exact_p=binomtest(a,a+b).pvalue if a+b else 1.))
    for name,q in (("control",rows),("witness",witness),("coverage",bounds),("groups",cost),("paired",comparisons),("axes",risks)):
        if q:export(out/(name+".csv"),q)
    result(dict(roots=CPARENTS,policies=METHODS,strict=12,selected="drive",pair_count=len(comparisons),witnesses=len(witness)))
def plan():
    verify_graph("ofcontrol",True)
    return dict(summary=Task("mx_ofsummary.py",(),files=SC_FILES))
if __name__=="__main__":collect(Path(os.environ["MX_OUT"]))
