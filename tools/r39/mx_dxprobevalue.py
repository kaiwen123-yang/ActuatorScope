"""A: can even perfect selection pay for these preparation actions?
A conditional retrospective screen on the fixed three-action set. No controller is trained on its own parent.
"""
from mx_dxjointpulse import *
def plan():
    verify_graph("dxjointpulse",True)
    return {"summary":Task("mx_dxprobevalue.py",files=ABCFILES+("mx_dxjointpulse.py",DIR/"dxjointpulse/summary/done.json"))}

def estimates(x,y,fold):
    # Leave out both repeats of every combination of drive, material and mechanism for fitting.
    output=np.zeros_like(y)
    for code in np.unique(fold):
        train=fold!=code
        a=x[train].reshape(-1,x.shape[-1]);m=a.mean(0);s=np.maximum(a.std(0),1.e-6)
        design=np.column_stack((np.ones(len(a)),(a-m)/s))
        v=y[train].reshape(-1,2)
        W=np.linalg.solve(design.T@design+.30*len(a)*np.diag(np.r_[0.,np.ones(len(m))]),design.T@v)
        output[~train]=W[0]+((x[~train]-m)/s)@W[1:]
    return output

def main(out):
    trials=[dict(np.load(verify(DIR/"dxjointpulse"/f"p{i}")/"trials.npz"))for i in range(0,ABC_N,ABC_STEP)]
    v=np.concatenate([r["y"]for r in trials]);h=np.concatenate([r["h"]for r in trials])
    def arm(name):
        return GRID_ABC.index((name,"gate_features","paired",False))
    natural=v[:,:,:,arm("natural")]
    p=h[:,:,:,arm("natural")]
    key=p[...,2].astype(int)
    assert np.all((key==1)|(key==2))
    options=[natural]
    for j in (1,2):
        options.append(np.where((key==j)[...,None],v[:,:,:,arm("forced")],v[:,:,:,arm("mirror")]))
    table=np.stack(options,3)
    decision=p[:,:,:,1].astype(int)
    chosen=np.take_along_axis(table,decision[...,None,None],axis=3)[:,:,:,0]
    np.testing.assert_array_equal(chosen,v[:,:,:,arm("directed")])
    eq=joint_contact(table,natural[:,:,:,None,:])
    scope=[]
    for j,name in enumerate(("negative","positive")):
        ok=eq["joint"][...,j+1].all(2)
        scope.append(dict(action=name,conditions=ok.size,force=int(eq["force"][...,j+1].all(2).sum()),
            task=int(eq["task"][...,j+1].all(2).sum()),joint=int(ok.sum()),
            burden=int(eq["burden"][...,j+1].any(2).sum()),over5=int(eq["over5"][...,j+1].any(2).sum())))
    # Only first integration density's preparation features. No later fields in the cross-fit.
    x=p[:,:,0,3:13]
    np.testing.assert_array_equal(x[:,0],x[:,2])
    panels=[];detail=[]
    for metric,y in (("force_N",table[...,0]),("utility",preference(table))):
        y=y.mean(2)
        delta=y[:,:,1:]-y[:,:,:1]
        pred=estimates(x,delta,np.arange(ABC_N)%48)
        gate=np.concatenate([np.zeros_like(pred[:,:,:1]),pred],2).argmin(2)
        legal=y.argmin(2)
        same=legal.copy()
        same[:,0]=same[:,2]=(y[:,0]+y[:,2]).argmin(1)
        post=decision[:,:,0]
        np.testing.assert_array_equal(post[:,0],post[:,2])
        np.testing.assert_array_equal(gate[:,0],gate[:,2])
        for typ,ch in (("natural",np.zeros_like(legal)),("directed",post),("crossfit",gate),
                    ("tie_unchanged_late",same),("future",legal)):
            values=np.take_along_axis(y,ch[...,None],axis=2)[...,0]
            for j,g in enumerate((*STAGES,"all")):
                selected=ch[:,j]if j<3 else ch
                change=(values-y[...,0])
                result0=change[:,j]if j<3 else change.mean(1)
                panels.append(dict(metric=metric,rule=typ,stage=g,n=len(result0),conditions=selected.size,
                     moved=int((selected>0).sum()),negative=int((selected==1).sum()),positive=int((selected==2).sum()),
                     score=float((values[:,j]if j<3 else values).mean()),delta=float(result0.mean()),
                     improve=int((result0< -1.e-7).sum()),worse=int((result0>1.e-7).sum())))
        for j,k in enumerate(STAGES):
            difficulty=delta[:,j].min(1)
            detail.append(dict(metric=metric,stage=k,n=len(difficulty),
                 gain_over_005=int((difficulty<-.005).sum()),gain_over_010=int((difficulty<-.01).sum()),
                 avg_predicted_change=pred[:,j].mean(),avg_actual_change=delta[:,j].mean()))
    export(out/"selection.csv",panels);export(out/"feasibility.csv",scope);export(out/"availability.csv",detail)
    result(dict(root=ABC_SEED,n=ABC_N,groups=48,training_per_fold=94,options=[0.,-.35,.35],
           joint_any=int(eq["joint"].all(2).any(2).sum()),same_decisions=True))
if __name__=="__main__":main(Path(os.environ["MX_OUT"]))
