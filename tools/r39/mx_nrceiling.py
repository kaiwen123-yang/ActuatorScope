"""Audit the successive losses from availability, noise, controller variability and selection.
No new fit, no new simulated trajectory, no substitution for the primary outcomes.
"""
from mx_nrjoint import *
from mx_nrconfirm import FOLLOW,CONTROL,RULES_C
from mx_flow import verify_graph
def collect(root):
    if root in TEST:
        g=labels(root)["y"][:,:,:,:,0,:,:40]
        with np.load(verify(DIR/"nrjoint"/f"s{root}")/"choices.npz")as f:
            selected=f["ids"][:,:,POLICIES.index("primary")]
        return g,[(list(range(1,K_DEPLOY)),selected,"primary")]
    d=pack([dict(np.load(verify(DIR/"nrconfirm"/job(root,i,"d"))/"plans.npz"))for i in range(N)])
    g=np.stack([np.load(verify(DIR/"nrconfirm"/job(root,i,"t"))/"actual.npz")["y"]for i in range(N)])[...,:len(CONTROL),:40]
    c=d["score"][:,:,5:7];valid=d["gain"][:,:,5:7]>0.
    chosen=np.where(valid.any(2),5+np.where(valid,c,np.inf).argmin(2),0)
    ranked=d["picks"][:,:,1]
    return g,[(list(range(1,len(CONTROL))),ranked,"rank"),([5,6],chosen,"shared_two"),
            (list(range(1,len(CONTROL))),np.full_like(ranked,4),"joint")]
def check(out):
    rows=[];misses=[];sites=[]
    for root in (*TEST,*FOLLOW):
        y,opts=collect(root)
        f=joint_contact(y,y[...,:1,:])
        flags={k:v.all(3)for k,v in f.items()if k in ("force","task","joint")}
        flags["large"]=flags["joint"]&((y[...,1]-y[...,:1,1])<-.01).all(3)
        for slots,idx,mode in opts:
            assert np.isin(idx,[0,*slots]).all()
            for k,q in flags.items():
                z=q[...,slots]
                available=z.any((1,2,3))
                each=z.any(3).all((1,2))
                steady=z.all(2).any(2).all(1)
                same=z.all((1,2)).any(1)
                accepted=np.take_along_axis(q,idx[:,:,None,None],axis=3)[...,0].all((1,2))
                assert np.all(~accepted|steady)
                rows.append(dict(root=root,method=mode,criterion=k,n=N,one_at_least=int(available.sum()),
                         each_has_one=int(each.sum()),repeat_eligible=int(steady.sum()),same_action=int(same.sum()),
                         selected=int(accepted.sum()),no_option=int((~available).sum()),
                         unstable_condition=int((available&~each).sum()),incompatible_future=int((each&~steady).sum()),
                         missed=int((steady&~accepted).sum())))
                if k=="joint":
                    for i in np.flatnonzero(steady):
                        viable=[np.array(slots)[v].tolist()for v in z[i].all(1)]
                        misses.append(dict(root=root,method=mode,parent=i,selected=int(accepted[i]),
                            selected_slots=" ".join(map(str,idx[i])),eligible_slots="|".join(" ".join(map(str,v))for v in viable)))
            chosen=np.take_along_axis(y,idx[:,:,None,None,None,None],axis=4)[...,0,:]
            change=chosen-y[...,0,:]
            samepass=joint_contact(chosen,y[...,0,:])
            for m in range(3):
                taskok=samepass["task"][:,m].all(2)
                over=(change[:,m,:,:,16:]>DRY).any(2)
                r=over[...,:12].any(-1);p=over[...,12:].any(-1)
                sites.append(dict(root=root,method=mode,seed=45101+m,n=N,futures=2*N,
                    task=int(taskok.sum()),only_rms=int((taskok&r&~p).sum()),only_peak=int((taskok&~r&p).sum()),
                    both=int((taskok&r&p).sum()),joint=int((taskok&~r&~p).sum()),
                    over5_in_task=int((taskok&samepass["over5"][:,m].any(2)).sum())))
    for k,tab in (("constraints",rows),("misses",misses),("lost",sites)):export(out/(k+".csv"),tab)
    result(dict(roots=[*TEST,*FOLLOW],n=N,groups=len(rows)))
def plan():
    for k in ("nrresult","nrconfirm"):verify_graph(k,True)
    files=SELECT_FILES+("mx_nrjoint.py","mx_nrconfirm.py","nr_direction.py",DIR/"nrresult/summary/done.json",DIR/"nrconfirm/summary/done.json")
    return {"summary":Task("mx_nrceiling.py",("summary",),files=files)}
if __name__=="__main__":check(Path(os.environ["MX_OUT"]))
