"""Exact opportunity and outcome levels for a fixed action set, without changing any tolerance."""
from mx_dxbanktest import *
from dx_contactctl import DRY,joint_contact
import csv
CHECK_FILES=tuple(dict.fromkeys(BANK_FILES+("mx_dxbanktest.py","dx_contactctl.py",
          DIR/"dxbanktest/summary/done.json",DIR/"dxjointmodel/summary/done.json")))
LOADS=("current_rms","shaft_rms","current_peak","shaft_peak")

def collect_banks():
    q=np.concatenate([np.load(verify(DIR/f"dxjointmodel/p{i}")/"measurement.npz")["score"]
          for i in range(0,JOINT_N,JOINT_BLOCK)]).transpose(0,2,1,3,4)
    records=[dict(np.load(verify(DIR/f"dxbanktest/p{i}")/"table.npz"))for i in range(0,BKT_N,BKT_STEP)]
    v=np.concatenate([b["scores"]for b in records]).transpose(0,2,1,3,4)
    w=np.concatenate([b["actions"]for b in records]).transpose(0,2,1,3,4,5)
    d=np.concatenate([b["choice"]for b in records]).transpose(0,2,1,3,4)
    return q,v,w,d

def each_case(q,v,w):
    where=verify(DIR/"dxjointmodel/summary")
    for r in csv.DictReader((where/"opportunity.csv").open()):
        yield "plans",r["reference"],q[:,:,:,1:8,:40],q[:,:,:,JOINT_ARMS.index(r["reference"]),:40],r
    where=verify(DIR/"dxbanktest/summary")
    for r in csv.DictReader((where/"possible.csv").open()):
        label=r["preparation"];j=SW_PROFILES.index(label)
        yield label,r["reference"],w[:,:,:,j,1:,:40],v[:,:,:,BKT_CODES.index(r["reference"]),:40],r

def attrition(v,b):
    delta=v-b[:,:,:,None]
    q=joint_contact(v,b[:,:,:,None])
    force,motion,task,joint=[q[k].all(2)for k in ("force","kinematic","task","joint")]
    extra=(delta[...,16:]>DRY).any(2).reshape(*task.shape,4,6)
    assert np.array_equal(task&~extra.any((-1,-2)),joint)
    substantial=(delta[...,1]<-.01).all(2)&joint
    stages=[k.any(-1)for k in (force,motion,task,joint)]
    n=len(v);trials=3*n
    assert force.shape[:2]==(n,3)
    counts=[int(y.sum())for y in stages]
    missing=stages[2]&~stages[3]
    # Fewest measured violations among task-passing candidates in the same parent and mechanism.
    def minimum(counts):
        return np.where(task,counts,999).min(2)[missing]
    items=minimum(extra.sum((-1,-2)))
    axes=minimum(extra.any(-2).sum(-1))
    attr=[]
    for c,k in enumerate(LOADS):
        each=extra[...,c,:]
        all_others=np.delete(extra,c,axis=-2).any((-1,-2))
        attr.append(dict(category=k,blocked=int((missing&~(task&~each.any(-1)).any(2)).sum()),
             alone=int((missing&(task&~all_others).any(2)).sum()),
             **{"axis"+str(j+1):int((missing&~(task&~each[...,j]).any(2)).sum())for j in range(6)}))
    # Best per-parent fixed move earns credit on each mechanism it covers.
    fixed=joint.sum(1).max(1)
    oracle=joint.any(-1).sum(1)
    assert np.all(oracle>=fixed)
    basic=dict(n=n,conditions=trials,options=v.shape[3],force=counts[0],motion=counts[1],task=counts[2],joint=counts[3],
          above01=int(substantial.any(2).sum()),no_force=trials-counts[0],lost_position=counts[0]-counts[1],
          lost_contact=counts[1]-counts[2],lost_load=counts[2]-counts[3],
          all_three=int((fixed==3).sum()),best_fixed=int(fixed.sum()),perfect_information=int(oracle.sum()),
          possible_increment=int((oracle-fixed).sum()),parents_with_increment=int((oracle>fixed).sum()),
          conditions_one_channel=int((items==1).sum()),conditions_one_axis=int((axes==1).sum()),
          min_channel_median=float(np.median(items))if items.size else "",
          min_axis_median=float(np.median(axes))if axes.size else "")
    assert sum(basic[k]for k in ("no_force","lost_position","lost_contact","lost_load","joint"))==trials
    return basic,attr

def recover(v,d):
    rows=[]
    for idx,name in enumerate(SW_PROFILES):
        for b in (0,4):
            ref=v[:,:,:,b,:40]
            def ok(k):return joint_contact(v[:,:,:,k,:40],ref)["joint"].all(2)
            x=ok(1+idx*4);y=ok(2+idx*4);oracle=ok(3+idx*4)
            switch=d[:,:,:,idx,1].all(2)
            correct=(d[:,:,:,idx,0]==np.arange(3)[None,:,None]).all(2)
            assert not ((x!=y)&~switch).any()
            assert not ((oracle!=y)&correct).any()
            for group,mask in (("all",np.ones_like(x)),("correct",correct),("wrong",~correct)):
                rows.append(dict(preparation=name,reference=BKT_CODES[b],group=group,conditions=int(mask.sum()),
                    switched=int((mask&switch).sum()),masked=int((mask&x).sum()),read=int((mask&y).sum()),
                    gained=int((mask&~x&y).sum()),lost=int((mask&x&~y).sum()),retained=int((mask&x&y).sum()),
                    known=int((mask&oracle).sum())))
    return rows

def plan():
    for k in ("dxbanktest","dxjointmodel"):verify_graph(k,True)
    return {"summary":Task("mx_dxvalueaudit.py",("summary",),files=CHECK_FILES)}

def audit_values(out):
    plans,v,w,d=collect_banks()
    rows=[];loads=[]
    for name,base,menu,ref,control in each_case(plans,v,w):
        q,extra=attrition(menu,ref)
        assert q["joint"]==int(control["any"])and q["above01"]==int(control.get("large",control.get("substantial")))
        assert q["all_three"]==int(control.get("common",control.get("all_three")))
        rows.append(dict(menu=name,reference=base,**q))
        loads.extend(dict(menu=name,reference=base,**a)for a in extra)
    export(out/"funnel.csv",rows);export(out/"load.csv",loads);export(out/"changed.csv",recover(v,d))
    result(dict(registries=2,verified=len(rows),scenarios=JOINT_FACTORS,parents_per_study=96,threshold=DRY))
if __name__=="__main__":audit_values(Path(os.environ["MX_OUT"]))
