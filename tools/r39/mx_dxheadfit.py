"""Match the post-training schedule of the frozen coupled branch, changing only packet inputs and the state anchor."""
from mx_dxheadprep import *
BH_FIT_FILES=BHC_FILES+("mx_dxheadprep.py",DIR/"dxheadprep/summary/done.json")

def refit(source,name,seed,out,pilot=False):
    setup(seed)
    assert source in BHC_REFS[:-1] and name in BHC_TRAIN
    X=[];Y=[]
    jobs=windows_bs("fit")
    for key in (jobs[:1]if pilot else jobs):
        with np.load(verify(DIR/"dxheadprep"/key,False)/"blocks.npz")as q:
            X.append(q["v_"+source]);Y.append(q["f_"+source])
    base=np.stack([np.concatenate(Y)]*5,-1)
    data=dict(X=np.concatenate(X),base=base)
    _,truth,g=collect_bs("fit","labels",1 if pilot else None)
    np.testing.assert_array_equal(np.arange(len(truth)),g[:,0,0])
    x=tens(data);y=torch.tensor(truth,device="cuda",dtype=torch.float32)
    model=ReadHead(name).cuda();learning_rate=torch.tensor(.002,device="cuda")
    optim=torch.optim.AdamW(model.parameters(),lr=learning_rate,weight_decay=.0005,fused=True,capturable=True)
    steps=32 if pilot else BS_STEPS
    rng=np.random.default_rng(seed)
    table=torch.as_tensor(rng.integers(0,len(y),(steps,BS_BATCH)),device="cuda")
    index=torch.empty_like(table[0])
    def step():
        optim.zero_grad(set_to_none=True)
        v=model.loss({k:t[index]for k,t in x.items()},y[index])
        v.backward()
        norm=nn.utils.clip_grad_norm_(model.parameters(),.8,foreach=True)
        optim.step()
        return torch.stack([v.detach(),norm.detach()])
    graph=torch.cuda.CUDAGraph()
    stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
    scores=[]
    with torch.cuda.stream(stream):
        for i in range(5):
            index.copy_(table[i]);scores.append(step())
        with torch.cuda.graph(graph,stream=stream):u=step()
        for i in range(5,steps):
            if i==steps*2//3:learning_rate.fill_(.00055)
            if i==steps*9//10:learning_rate.fill_(.00015)
            index.copy_(table[i]);graph.replay();scores.append(u.clone())
    torch.cuda.current_stream().wait_stream(stream)
    score=torch.stack(scores).cpu().numpy()
    assert np.isfinite(score).all()and score[:,0].std()>0.
    model=model.cpu().eval()
    coeff={k:v.detach().numpy()for k,v in model.state_dict().items()if k not in ("D","low")}
    frame=data["X"][0]
    with torch.no_grad():target=model(torch.from_numpy(frame[None]))[0].numpy()
    errors=[]
    for features,val in zip(frame,target):
        reader=SingleHead(coeff)
        numerical=np.array([reader.step(vec)for vec in features])
        errors.append(np.max(abs(numerical-val)))
    assert max(errors)<1.e-5
    print(name,seed,score[-16:,0].mean(),max(errors),flush=True)
    if out is None:return
    save(out/"head.npz",**coeff)
    torch.save(model.state_dict(),out/"state.pt")
    save(out/"trajectory.npz",loss=score)
    result(dict(teacher=source,method=name,seed=seed,parameters=sum(p.numel()for p in model.parameters()),updates=steps,
            minimum=float(score[:,0].min()),tail=float(score[-128:,0].mean()),gap=float(max(errors)),parents=len(y)))

def bh_id(source,k,s):return source+"_"+k+"_"+str(s)
def bh_dir(source,k,s):
    if source=="frozen":return verify(DIR/"dxreadfit"/br_id(k,s))
    return verify(DIR/"dxheadfit"/bh_id(source,k,s))

def plan():
    verify_graph("dxheadprep",True)
    jobs={bh_id(b,k,s):Task("mx_dxheadfit.py",(b,k,s),files=BH_FIT_FILES,gpu=2450)
          for s in BS_SEED for b in BHC_REFS[:-1]for k in BHC_TRAIN}
    jobs["summary"]=Task("mx_dxheadfit.py",("summary",),tuple(jobs))
    return jobs

def final_bh():
    fits=[json.loads((dep(bh_id(b,k,s))/"result.json").read_text())for s in BS_SEED for b in BHC_REFS[:-1]for k in BHC_TRAIN]
    assert all(t["parameters"]==21793 and t["parents"]==512 and t["updates"]==BS_STEPS for t in fits)
    result(dict(fits=fits,teacher_seed=OCT_SEEDS[0],maximum_packet_gap=max(t["gap"]for t in fits)))

if __name__=="__main__":
    b=sys.argv[1]
    if b=="summary":final_bh()
    else:refit(b,sys.argv[2],int(sys.argv[3]),Path(os.environ["MX_OUT"]))
