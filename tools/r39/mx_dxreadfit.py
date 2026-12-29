"""Post-training on whole new simulated parents. Freeze the teachers and the original state and response heads."""
from mx_dxseparate import *
BR_FILES=SPLIT_B_FILES+("mx_dxseparate.py",DIR/"dxseparate/summary/done.json")

def run_head(name,seed,out,pilot=False):
    setup(seed)
    data,t,g=collect_bs("fit",limit=1 if pilot else None)
    assert data["X"].shape==(len(t),8,LEN_D,BS_INPUT)
    np.testing.assert_array_equal(np.arange(len(t)),g[:,0,0])
    x=tens(data);y=torch.tensor(t,device="cuda",dtype=torch.float32)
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
    result(dict(method=name,seed=seed,parameters=sum(p.numel()for p in model.parameters()),updates=steps,
            minimum=float(score[:,0].min()),tail=float(score[-128:,0].mean()),gap=float(max(errors)),parents=len(y)))

def br_id(k,s):return k+"_"+str(s)
def plan():
    verify_graph("dxseparate",True)
    jobs={br_id(k,s):Task("mx_dxreadfit.py",(k,s),files=BR_FILES,gpu=2450)for s in BS_SEED for k in BS_FNS}
    jobs["summary"]=Task("mx_dxreadfit.py",("summary",),tuple(jobs))
    return jobs

def verify_heads():
    fits=[json.loads((dep(br_id(k,s))/"result.json").read_text())for s in BS_SEED for k in BS_FNS]
    assert all(x["parents"]==512 and x["updates"]==BS_STEPS and x["parameters"]==21793 for x in fits)
    result(dict(fits=fits,max_error=max(x["gap"]for x in fits),original_state="coupled_pair",original_seed=OCT_SEEDS[0]))

if __name__=="__main__":
    if sys.argv[1]=="summary":verify_heads()
    else:run_head(sys.argv[1],int(sys.argv[2]),Path(os.environ["MX_OUT"]))
