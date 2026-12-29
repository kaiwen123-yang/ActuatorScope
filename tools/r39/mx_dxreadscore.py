"""Balanced test of calibrated current-force readouts and independent feedback corrections."""
from mx_dxreadfit import *
RS_FILES=BR_FILES+("mx_dxreadfit.py",DIR/"dxreadfit/summary/done.json")
RS_SCORES=BS_ALWAYS+BS_FNS
RS_PAIRS=(("frozen","gru"),("frozen","linear"),("frozen","features"),("frozen","local"),
         ("features","gru"),("old_band","frozen"),("blend","frozen"),
         ("state","frozen"),("state_raw","frozen"),("state_raw","state"),
         ("interaction","state"),("interaction_raw","state_raw"),("interaction_raw","interaction"),
         ("interaction","frozen"),("interaction_raw","frozen"),("interaction_raw","gru"),
         ("track","frozen"),("filtered","frozen"),("track_raw","track"),("filtered_raw","filtered"),
         ("filtered","track"),("filtered_raw","track_raw"))
RS_METRICS=("force_N","drive_N","external_N","command_N","drive_command_N","external_command_N",
            "feedback_N","feedback_filtered_N","feedback_command_N","feedback_du_N","slow_bias_N",
            "force_after_both_N","motion_error_N","command_unchanged_N","double_difference_energy_N")
RS_PRIMARY=("force_N","drive_N","external_N","command_N","drive_command_N","external_command_N",
            "feedback_N","feedback_filtered_N","feedback_du_N","slow_bias_N","force_after_both_N")
def head_task(k,out):
    setup(41750)
    x=collect_bs("check","features")[0]
    trace=[];gaps=[]
    with torch.no_grad():
        for seed in BS_SEED:
            model=ReadHead(k)
            model.load_state_dict(torch.load(verify(DIR/"dxreadfit"/br_id(k,seed))/"state.pt",
                            map_location="cpu",weights_only=True))
            model.eval()
            u=torch.from_numpy(x["X"])
            c=torch.cat([model(v)for v in u.split(24,dim=0)])
            for cutoff in (5,17,36,53):
                a=model(u[:4,:,:cutoff])
                gaps.append(float((a-c[:4,:,:cutoff]).abs().max()))
            trace.append(c.numpy())
    assert max(gaps)<1.e-5 and np.isfinite(trace).all()
    save(out/"estimate.npz",d=np.stack(trace))
    result(dict(method=k,n=len(trace[0]),prefix=max(gaps)))

def measured_bs(f,signal,truth,local):
    n=len(f)
    e=f-truth
    s=signal-truth
    goal=local+slow_lp(truth-local)
    def split(q):
        return correction_contrasts()@q[:,:,20:50]
    def mag(q):return np.sqrt(np.square(q).mean(-1)).mean(1)
    d=split(e);m=split(s)
    values=[mag(e),*(mag(d[:,i:i+j])for i,j in ((0,4),(4,4),(8,4),(12,2),(14,2))),
          mag(s),mag(signal-goal),mag(m[:,8:12]),mag(m[:,12:14]),
          abs(s[:,:,20:46].mean(-1)).mean(-1),mag(e[:,6:]),mag(e[:,2:4]),mag(e[:,::2]),mag(split(truth)[:,12:14])]
    result0=np.column_stack(values)
    assert np.isfinite(result0).all()and result0.shape==(n,len(RS_METRICS))
    return result0

def groups_rs(vals):
    data=np.arange(len(vals))
    yield "all",vals
    yield "unseen",vals[data%4>=2]
    yield "familiar",vals[data%4<2]
    for j,key in enumerate(C_MATERIALS):yield key,vals[data//16%3==j]
    for j,key in enumerate(FA_DRIVE):yield key,vals[data//4%4==j]

def summary_rs(out):
    x,y,t=collect_bs("check")
    np.testing.assert_array_equal(t[:,0,0],np.arange(len(t)))
    target=y.astype(float)
    ref=x["base"].astype(float)
    baseline=ref[...,4];local=ref[...,0]
    scores={};records=[];trials=[];tests=[];contrasts=[];prefix=[]
    for method in RS_SCORES:
        if method in BS_FNS:
            path=dep(method)
            prefix.append(json.loads((path/"result.json").read_text())["prefix"])
            adjustments=np.load(path/"estimate.npz")["d"].astype(float)
            versions=BS_SEED
        else:versions=(0,)
        rows=[]
        for j,s in enumerate(versions):
            if method in BS_ALWAYS:
                current=ref[...,BS_ALWAYS.index(method)]
                signal=local+slow_lp(current-local)
            elif unit_bs(method)in ("track","filtered"):
                current=baseline
                signal=x["mixed"]+adjustments[j]
                np.testing.assert_array_equal(current,baseline)
            else:
                current=baseline+adjustments[j]
                signal=local+slow_lp(current-local)
            m=measured_bs(current,signal,target,local)
            rows.append(m)
            trials.append(dict(method=method,seed=s,n=len(m),**dict(zip(RS_METRICS,m.mean(0)))))
        scores[method]=np.mean(rows,axis=0)
        for group,v in groups_rs(scores[method]):
            records.append(dict(method=method,group=group,n=len(v),**dict(zip(RS_METRICS,v.mean(0)))))
    for a,b in RS_PAIRS:
        for group,d in groups_rs(scores[a]-scores[b]):
            if group not in ("all","unseen","spatial"):continue
            for key in RS_PRIMARY:
                if (unit_bs(a)in ("track","filtered"))and key not in ("feedback_N","feedback_filtered_N","feedback_du_N","slow_bias_N"):continue
                tests.append((dict(group=group,method=a,reference=b,metric=key),d[:,RS_METRICS.index(key)]))
    for meta,q in tests:
        width=student.ppf(1.-.025/len(tests),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
        contrasts.append(dict(**meta,n=len(q),delta=q.mean(),lo=q.mean()-width,hi=q.mean()+width,lower=int((q<0).sum())))
    save(out/"paired.npz",**scores)
    export(out/"statistics.csv",records);export(out/"seeds.csv",trials);export(out/"pairs.csv",contrasts)
    result(dict(n=len(y),seed=FA_GRIDS["check"][0],methods=RS_SCORES,pairs=len(tests),heads=BS_FNS,
                base_order=BS_ALWAYS,trained_seeds=BS_SEED,max_prefix=max(prefix),rows=int(y.size)))

def plan():
    verify_graph("dxreadfit",True)
    jobs={k:Task("mx_dxreadscore.py",(k,),files=RS_FILES)for k in BS_FNS}
    jobs["summary"]=Task("mx_dxreadscore.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];o=Path(os.environ["MX_OUT"])
    if k=="summary":summary_rs(o)
    else:head_task(k,o)
