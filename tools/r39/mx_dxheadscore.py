"""Matched causal post-training on a new 384-parent factorial simulation.
Subtract the slow part of the mechanism-action correction and test against simple shrinkage.
"""
from mx_dxheadfit import *
BH_SCORE_FILES=BH_FIT_FILES+("mx_dxheadfit.py",DIR/"dxheadfit/summary/done.json")
BH_CASES=("original","state","interaction","half","high05","high20","high50","low20")
BH_MEASURES=BHC_FIELDS[:-1]+("wrong_sign_N",)
BH_INDEX=tuple(s+"_"+m for s in BHC_REFS for m in BH_CASES)
BH_REPORT=("force_N","drive_command_N","external_command_N","command_N","feedback_N","wrong_sign_N")
BH_PAIRS=tuple(dict.fromkeys([*((s+"_high20",s+"_"+t)for s in BHC_REFS for t in
        ("original","state","interaction","half","low20")),
        *(("frozen_"+m,t+"_"+m)for m in ("original","state","interaction","high20")for t in BHC_REFS[:-1]),
        *(("frozen_high20",s+"_interaction")for s in BHC_REFS[:-1]),
        ("frozen_high20","blend"),("frozen_interaction","blend"),("frozen_original","blend")]))

def score_bh(f,target,local,tags):
    e=f-target
    du=correction_contrasts()
    actual=du@target[:,:,20:50];d=du@e[:,:,20:50]
    def avg(v):return np.sqrt(np.square(v).mean(-1)).mean(1)
    scores=[avg(e)]
    scores.extend(avg(d[:,j:j+n])for j,n in ((0,4),(4,4),(8,4),(12,2),(14,2)))
    scores.append(abs(e[:,:,20:46].mean(2)).mean(1))
    scores.append(avg(e[:,6:]))
    scores.append(avg(local+smooth_bs(f-local)-target))
    scores.append(abs(d[:,12:14]).max((1,2)))
    sel=tags[:,4:,6,None]+np.arange(1,6)
    scores.append(avg(np.take_along_axis(e[:,4:],sel,axis=2)))
    val=actual[:,12:14]
    pred=val+d[:,12:14]
    scores.append((abs(val)*(pred*val<=0.)).mean((1,2)))
    m=np.column_stack(scores)
    assert m.shape==(len(f),len(BH_MEASURES))and np.isfinite(m).all()
    return m

def head_path(s,kind,seed):
    net=ReadHead(kind)
    net.load_state_dict(torch.load(bh_dir(s,kind,seed)/"state.pt",map_location="cpu",weights_only=True))
    return net.cpu().eval()

@torch.no_grad()
def prepare_bh(s,out):
    setup(41750)
    chunks=[]
    for i in bh_dev_batches():
        with np.load(verify(DIR/"dxheadprep"/f"c{i}",False)/"blocks.npz")as data:chunks.append(data["v_"+s])
    vectors=torch.from_numpy(np.concatenate(chunks))
    preds=[];prefix=[];causal=[]
    for seed in BS_SEED:
        group=[]
        for key in BHC_TRAIN:
            net=head_path(s,key,seed)
            y=torch.cat([net(v)for v in vectors.split(16,dim=0)])
            for k in (7,23,44):
                b=net(vectors[:4,:,:k])
                prefix.append(float(abs(b-y[:4,:,:k]).max()))
            group.append(y.numpy())
        corrections=group[1]
        old=0.
        lp=[]
        for v in np.moveaxis(corrections,-1,0):
            old=(1.-BHC_PRIMARY)*old+BHC_PRIMARY*v
            lp.append(old)
        pred=due_bs(np.zeros_like(corrections),corrections,BHC_PRIMARY)
        gap=abs(pred-(corrections-np.stack(lp,axis=-1))).max()
        causal.append(float(gap));preds.append(group)
    assert max(prefix)<1.e-5 and max(causal)<1.e-5
    save(out/"corrections.npz",q=np.array(preds))
    result(dict(base=s,n=len(vectors),prefix=max(prefix),causal=max(causal)))

def bh_result(out):
    chunks=[];joint=[]
    for i in bh_dev_batches():
        r=verify(DIR/"dxheadprep"/f"c{i}",False)
        with np.load(r/"blocks.npz")as f:chunks.append({k:f[k]for k in f if not k.startswith("v_")})
        with np.load(r/"truth.npz")as d:joint.append(dict(d))
    arrays={k:np.concatenate([q[k]for q in chunks]).astype(float)for k in chunks[0]}
    truth=np.concatenate([q["force"]for q in joint]).astype(float)
    meta=np.concatenate([q["meta"]for q in joint])
    np.testing.assert_array_equal(meta[:,0,0],np.arange(BHC_SIZE))
    rows=[];details=[];tests=[];pairs=[];values={}
    def evaluate(x):return score_bh(x,truth,arrays["local"],meta)
    for s in BHC_REFS:
        corrections=np.load(dep(s)/"corrections.npz")["q"].astype(float)
        base=arrays["f_"+s]
        for m in BH_CASES:
            all_runs=[];key=s+"_"+m
            for j,seed in enumerate(BS_SEED):
                state,interaction=corrections[j]
                if m=="original":estimate=base
                elif m=="state":estimate=base+state
                elif m=="interaction":estimate=base+interaction
                elif m=="half":estimate=base+.5*interaction
                elif m=="low20":estimate=base+smooth_bs(interaction,.2)
                else:estimate=due_bs(base,interaction,int(m[-2:])*.01)
                scored=evaluate(estimate);all_runs.append(scored)
                details.append(dict(method=key,seed=seed if m!="original"else 0,n=len(scored),
                     **dict(zip(BH_MEASURES,scored.mean(0)))))
                if m=="original":break
            values[key]=np.mean(all_runs,0)
    values["blend"]=evaluate(.5*(arrays["f_frozen"]+arrays["f_gru"]))
    values["local"]=evaluate(arrays["local"])
    def sections(z):
        ids=np.arange(len(z))
        yield "all",z
        yield "unseen",z[ids%4>=2]
        yield "familiar",z[ids%4<2]
        for j,tag in enumerate(C_MATERIALS):yield tag,z[ids//16%3==j]
        for j,tag in enumerate(FA_DRIVE):yield tag,z[ids//4%4==j]
    for k,scores in values.items():
        for tag,d in sections(scores):
            rows.append(dict(method=k,group=tag,n=len(d),**dict(zip(BH_MEASURES,d.mean(0)))))
    for a,b in BH_PAIRS:
        for tag,d in sections(values[a]-values[b]):
            if tag not in ("all","unseen"):continue
            for k in BH_REPORT:tests.append((dict(group=tag,method=a,reference=b,metric=k),d[:,BH_MEASURES.index(k)]))
    for code,q in tests:
        e=student.ppf(1.-.025/len(tests),len(q)-1)*q.std(ddof=1)/np.sqrt(len(q))
        pairs.append(dict(**code,n=len(q),delta=q.mean(),lo=q.mean()-e,hi=q.mean()+e,lower=int((q<0).sum())))
    save(out/"parents.npz",**values)
    export(out/"scores.csv",rows);export(out/"seeds.csv",details);export(out/"pairs.csv",pairs)
    result(dict(n=BHC_SIZE,rows=int(truth.size),families=BHC_REFS,tests=len(tests),primary=BHC_PRIMARY,
            root=BHC_SEED,versions=BH_CASES,checks=[json.loads((dep(s)/"result.json").read_text())for s in BHC_REFS]))

def plan():
    verify_graph("dxheadfit",True)
    jobs={k:Task("mx_dxheadscore.py",(k,),files=BH_SCORE_FILES)for k in BHC_REFS}
    jobs["summary"]=Task("mx_dxheadscore.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":bh_result(out)
    else:prepare_bh(k,out)
