"""Was the missing result feasible? Separate within-menu false predictions and decisions, by seed."""
from mx_lhconfirm import *
from mx_lhgrid import POLICIES
from jx_episode import latent
def audit(out):
    slot=[];table=[];access=[];channel=[]
    for seed in ROOTS:
        episodes=pack([dict(np.load(verify(DIR/"lhconfirm"/identity("t",seed,i))/"eval.npz"))for i in range(L)])
        data=pack([dict(np.load(verify(DIR/"lhconfirm"/identity("d",seed,i))/"plans.npz"))for i in range(L)])
        y=episodes["y"];flags=joint_contact(y[...,:40],y[...,:1,:40])
        control=flags["joint"].all(3);taskok=flags["task"].all(3)
        for metric,q in (("task",taskok),("joint",control)):
            feasible=q[...,1:5].all(2).any(-1).all(1)
            for j,k in enumerate(RANKS[1:],1):
                report=q[...,j]
                robust=report.all((1,2))
                assert not (robust&~feasible).any()
                table.append(dict(cohort=seed,criterion=metric,method=k,n=L,feasible=int(feasible.sum()),actual=int(robust.sum()),
                                  missed=int((feasible&~robust).sum()),future_successes=int(report.sum()),conditions=int(report.size)))
        for i in range(L):
            for a in range(1,5):
                if not control[i,:,:,a].all():continue
                for j in range(3):
                    rank=int(data["picks"][i,j,-1])
                    for m in sorted({a,rank}):
                        delta=y[i,j,:,:,m,16:40]-y[i,j,:,:,0,16:40]
                        p=data["risks"][i,j,m]
                        g=data["effect"][i,j,m,4:28]
                        slot.append(dict(cohort=seed,parent=i,seed=43201+j,feasible=FROZEN[a],slot=FROZEN[m],
                            selected=int(m==rank),selected_slot=FROZEN[rank],actual_pass=int(control[i,j,:,m].all()),
                            task_pass=int(taskok[i,j,:,m].all()),actual_up=int((delta>DRY).any((0,1)).sum()),
                            signed_up=int((g>DRY).sum()),risk_mean=p.mean(),risk_max=p.max(),risk_up=int((p>.32).sum()),
                            predicted_slide_drop_N=-data["effect"][i,j,m,1],actual_slide_drop_N=float((y[i,j,:,:,0,1]-y[i,j,:,:,m,1]).mean())))
        # Freeze operating points from the separate calibration fold. Both futures and densities
        # receive the same claims. Average seeds and futures within each parent.
        y0=y[...,1:5,16:40]-y[...,:1,16:40]
        active=data["gain"][:,:,None,None,1:5,None]>0.
        for model,pred in (("signed",data["effect"][:,:,1:5,4:28]>DRY),
                 ("aware_balanced",data["risks"][:,:,1:5]>.32),("aware_low",data["risks"][:,:,1:5]>.72)):
            for kind,sl in (("all",slice(None)),("rms_A",slice(0,6)),("rms_Nm",slice(6,12)),("peak_A",slice(12,18)),("peak_Nm",slice(18,24))):
                z=y0[...,sl];p=pred[:,:,None,None,:,sl]
                up=(z>DRY)&active;down=(z<=DRY)&active
                sm=lambda a:a.reshape(L,-1).sum(1)
                d,e=sm(up),sm(down);non=(d>0)&(e>0)
                fn=sm(up&~p);fp=sm(down&p)
                miss=fn[non]/d[non];alarm=fp[non]/e[non]
                channel.append(dict(cohort=seed,method=model,quantity=kind,n=L,eligible=int(non.sum()),
                    miss=miss.mean(),alarm=alarm.mean(),balanced=1.-.5*(miss+alarm).mean(),negative=int(e.sum()),positive=int(d.sum()),
                    missed=int(fn.sum()),false_count=int(fp.sum())))
    hist=pack([dict(np.load(verify(DIR/"lhgrid"/f"d{i}")/"legal.npz"))for i in range(L)])
    y=np.stack([np.load(verify(DIR/"lhgrid"/f"t{i}")/"actual.npz")["y"]for i in range(L)])
    correct=np.array([latent(C_ROOT,i)[0]for i in range(L)])[:,None]==hist["hyp"]
    f=joint_contact(y[...,:40],y[...,:1,:40])
    for k,b in (("margin","blind"),("margin7","blind7")):
        j=POLICIES.index(k);a=POLICIES.index(b)
        change=(abs(hist["moves"][:,:,j]-hist["moves"][:,:,a]).max((-2,-1))>1.e-10)
        for metric in ("task","joint"):
            q=f[metric].all((2,3))
            gain=q[...,j];hidden=q[...,a]
            access.append(dict(contrast=k,baseline=b,criterion=metric,n=L,reads=3*L,changed=int(change.sum()),
                        changed_all=int(change.all(1).sum()),correct=int(correct.sum()),correct_all=int(correct.all(1).sum()),
                        improves=int((gain&~hidden).sum()),lost=int((~gain&hidden).sum()),
                        all_read=int(gain.all(1).sum()),all_hidden=int(hidden.all(1).sum())))
    for k,r in (("witness",slot),("menu",table),("evidence",access),("signs",channel)):export(out/(k+".csv"),r)
    result(dict(n=L,cohorts=ROOTS,probe=False,information=C_ROOT))
def plan():
    for k in ("lhconfirm","lhgrid"):verify_graph(k,True)
    files=SIGNATURE+("mx_lhconfirm.py",DIR/"lhconfirm/summary/done.json")
    return {"summary":Task("mx_lhchoice.py",("summary",),files=files)}
if __name__=="__main__":audit(Path(os.environ["MX_OUT"]))
