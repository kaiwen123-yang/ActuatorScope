"""Factorial component replacements under the same nine internal noise scenarios.
These deliberately privileged hybrids isolate diagnostic error sources. They are not a control policy.
"""
from mx_dxhnoise import *
from itertools import product
CELLS_H=tuple(product((0,1),repeat=3))
PART_H=HN_FILES+("mx_dxhnoise.py",DIR/"dxhnoise/summary/done.json")
def replace_parts(inferred,known,bits):
    # p includes drive and payload. Contact hypothesis and initial state occupy distinct arrays.
    estimate=dict(inferred)
    args=list(inferred["inputs"])
    for flag,slot in zip(bits,(0,1,6)):
        if flag:args[slot]=known["inputs"][slot]
    estimate["inputs"]=tuple(args)
    return estimate

def task_h(first,out):
    folder=verify(DIR/"dxhnoise"/f"p{first}")
    with np.load(folder/"table.npz")as t:
        ref=t["metrics"];actions=t["actions"]
    weights=dict(np.load(verify(DIR/"dxphasecal/weights")/"smooth.npz"))
    results=[];mirror=[]
    for i in range(first,first+HN_STEP):
        tr=trial(HN_SEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        z,j=calibrate(tr)
        packet,receipt=initialize_h(tr,z,j,HN_START,weights)
        m=informed_model(packet,"attention")
        truth=privileged_model(tr,packet,receipt,False)
        pressures=eval_futures(tr,i,HN_SEED,HN_START)[:3]
        row=[]
        for code in CELLS_H:
            old="known9"if sum(code)==3 else "inferred9"if sum(code)==0 else None
            if old is None or i<6:
                hybrid=replace_parts(m,truth,code)
                ensemble=[linearise(with_noise(hybrid,v))for v in draw_scenarios(LC-HN_START,count=4)]
                u,_=screen_plan(ensemble)
                if old is not None:
                    err=abs(u-actions[i-first,SUN.index(old)]).max()
                    assert err<1.e-9
                    mirror.append(err)
            if old is None:
                actual=np.stack([[apply_horizon(t,packet,receipt,u,density)[0]for density in (2,4)]for t in pressures])
            else:actual=ref[i-first,:3,:,SUN.index(old)]
            row.append(actual)
        results.append(np.stack(row));print(i,flush=True)
        plant.robot.cache_clear()
    obs=np.stack(results).transpose(0,2,3,1,4)
    base=ref[:,:3,:,0]
    assert obs.shape==(HN_STEP,3,2,8,40)and np.isfinite(obs).all()
    save(out/"results.npz",y=obs,base=base)
    result(dict(first=first,n=HN_STEP,parity=float(max(mirror,default=0.)),checks=len(mirror)))

def review(out):
    p=[dep(f"p{i}")for i in range(0,HN_N,HN_STEP)]
    data=[dict(np.load(folder/"results.npz"))for folder in p]
    audit=[json.loads((folder/"result.json").read_text())for folder in p]
    v=np.concatenate([r["y"]for r in data]);baseline=np.concatenate([r["base"]for r in data])
    table=[];effects=[];summary=[]
    keys=("pressure_change_N","slide_change_N","joint","repeat3","task","burden","over5")
    for j,(motor,material,state)in enumerate(CELLS_H):
        a=v[:,:,:,j];d=a-baseline
        q=joint_contact(a,baseline)
        ok=q["joint"].all(2)
        burden=q["burden"].any(2)
        task=q["task"].all(2);severe=q["over5"].any(2)
        table.append(dict(real_dynamics=motor,real_surface=material,real_state=state,n=len(a),conditions=ok.size,
                joint=int(ok.sum()),repeat=int(ok.all(1).sum()),task=int(task.sum()),burden=int(burden.sum()),
                over5=int(severe.sum()),force_N=a[...,0].mean(),slide_N=a[...,1].mean(),
                gain_N=-d[...,1].mean(),large=int((ok&(d[...,1]<-.01).all(2)).sum())))
        summary.append(np.column_stack([d[...,0].mean((1,2)),d[...,1].mean((1,2)),ok.mean(1),ok.all(1),
                               task.mean(1),burden.mean(1),severe.mean(1)]))
    names=("dynamics","surface","state");n=7*len(keys)
    for code in CELLS_H[1:]:
        use=np.flatnonzero(code)
        sign=np.prod(np.array(CELLS_H)[:,use]*2.-1.,axis=1)
        diff=np.tensordot(sign,np.stack(summary),axes=(0,0))/(2**(3-len(use)))
        for key,d in zip(keys,diff.T):
            pad=student.ppf(1.-.025/n,len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
            effects.append(dict(replacement="_".join(names[i]for i in use),metric=key,n=len(d),
                                delta=d.mean(),lo=d.mean()-pad,hi=d.mean()+pad))
    export(out/"factorial.csv",effects)
    export(out/"table.csv",table)
    result(dict(seed=HN_SEED,n=HN_N,variants=CELLS_H,checks=sum(h["checks"]for h in audit),
         parity=max(h["parity"]for h in audit),actual_new=HN_N*6*2*3,comparisons=len(effects)))
def plan():
    verify_graph("dxhnoise",True)
    jobs={f"p{i}":Task("mx_dxhparts.py",(i,),files=PART_H)for i in range(0,HN_N,HN_STEP)}
    jobs["summary"]=Task("mx_dxhparts.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":review(out)
    else:task_h(int(k),out)
