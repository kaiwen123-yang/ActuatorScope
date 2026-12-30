"""Post-score influence and ranking audit. No model change and no selection threshold re-tuning."""
from mx_nrtest import *
from dx_contactctl import joint_contact
def audit(out):
    rows=[];utility=[];units=[];masses=[]
    for seed in NEW:
        files=verify(DIR/"nrtest"/str(seed))
        scores=dict(np.load(files/"pred.npz"));ok=scores["valid"]
        actual=read_set(seed,True);d=read_set(seed,False);z=changes(actual)
        valid=ok[:,None,:,None]
        y=actual["y"][...,:40];baseline=y[:,:,:1]
        f=joint_contact(y,baseline)
        weights=json.loads((verify(DIR/"nrcost/summary")/"result.json").read_text())
        for label,key,cut in (("lh","lh",.32),("parts","parts",.32),("heavy","heavy",weights["settings"]["heavy"]["cut"]),
                       ("blend","blend",weights["settings"][weights["blend"]]["cut"])):
            p=scores[key];alert=p[:,None]>cut
            for j in range(4):
                sl=slice(j*6,j*6+6)
                v=np.where((z[...,sl]>DRY)&valid,z[...,sl],0.)
                lost=v*(~alert[...,sl]);total=v.sum((1,2,3));fail=lost.sum((1,2,3))
                order=np.argsort(-fail)
                keep=(total.sum()-total)>1.e-10
                loo=(fail.sum()-fail[keep])/(total.sum()-total[keep])
                rows.append(dict(root=seed,method=label,measure=HEADS[4+j],n=len(v),sum_actual=total.sum(),
                   lost=fail.sum(),ratio=fail.sum()/total.sum(),maximum_parent=int(order[0]),
                   share_top1=fail[order[0]]/fail.sum(),share_top5=fail[order[:5]].sum()/fail.sum(),
                   loo_min=loo.min(),loo_max=loo.max(),worst_single=lost.max()))
                for axis in range(6):
                    tv=v[...,axis];l=lost[...,axis]
                    units.append(dict(root=seed,method=label,measure=HEADS[4+j],axis=axis+1,
                               total=tv.sum(),lost=l.sum(),fraction=l.sum()/tv.sum()if tv.sum()>0. else""))
            # Identical risk-only rule for all heads. No reference to the measured future.
            risk=p.mean(-1)+.12*p.max(-1)
            pick=np.where(ok.any(1),np.argmin(np.where(ok,risk,np.inf),1),0)
            ids=np.arange(len(pick));actual0=y[ids,:,pick]
            flag=joint_contact(actual0,baseline[:,:,0])
            ag=baseline[:,:,0,1]-actual0[...,1]
            utility.append(dict(root=seed,method=label,n=len(pick),issued=int((pick>0).sum()),
                task=int(flag["task"].all(1).sum()),joint=int(flag["joint"].all(1).sum()),
                large=int((flag["joint"]&(ag>.01)).all(1).sum()),
                per_future=int(flag["joint"].sum()),conditions=3*len(pick),slide_gain_N=ag.mean(),
                upper_task=int((f["task"].all(1)&ok).any(1).sum()),
                upper_joint=int((f["joint"].all(1)&ok).any(1).sum())))
    for name,v in (("influence",rows),("axes",units),("choices",utility)):export(out/(name+".csv"),v)
    result(dict(roots=NEW,futures=3,densities=1,controllers=1,exploratory=True))
def plan():
    verify_graph("nrtest",True)
    return {"summary":Task("mx_nrtail.py",("summary",),files=SIG+("mx_nrunseen.py","mx_nrtest.py","dx_contactctl.py",
         DIR/"nrtest/summary/done.json",DIR/"nrunseen/summary/done.json"))}
if __name__=="__main__":audit(Path(os.environ["MX_OUT"]))
