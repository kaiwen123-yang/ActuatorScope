"""Causal three-factor pressure experiment. All predictions locked before the scored suffix.

Training uses MX14 action tables. Input to stage one is the known start geometry only.
Stage two uses an estimate from the actual preparation. No hardware interface.
"""
from mx_offset import *
from mx_flow import write,verify_graph,digest

TEST=3996201
NTEST=128
SIZE_J=8
OFFSETS=(.50,1.50)
EST=("algebra","plain","structured")
BRANCHES=("keep","sense")
CONTROL=("pooled","conditional")
NJ=24
FILES_J=BASE_FILES+tuple("mx_"+f+".py"for f in ("contactid","offset","offset_score"))+(
    DIR/"offset/summary/done.json",DIR/"offset/lock/done.json")

def columns(x):
    """Bilinear mixture over the 3 known stiffness and 2 offset supports. No true class input."""
    K=np.clip(x[...,0],600,1200)
    low=np.maximum((900-K)/300.,0.)
    high=np.maximum((K-900)/300.,0.)
    a=np.stack([low,1.-low-high,high],-1)
    h=np.clip((x[...,1]-.4)/1.2,0.,1.)
    b=np.stack([1.-h,h],-1)
    return (a[...,None]*b[...,None,:]).reshape(*K.shape,6)

def prior(out):
    # Preserve conditional cells: training pose, stiffness, preload, preparation, B, C, release.
    lookup=verify(DIR/"offset/lock")
    training=np.concatenate([np.load(verify(DIR/"offset"/f"run{i}")/"results.npz")["values"]
                             for i in range(0,N_ID,PART)])
    y=training[:,:,:,:,1:4,:,:,FIELDS.index("full")].mean(-1).reshape(N_ID,6,4,3,2)
    assert .1<y.mean()<2. and .1<np.std(y)<2. and np.max(abs(y[...,0]-y[...,1]))>.01
    estimates=np.load(lookup/"estimated.npz")
    pre=np.stack([estimates[k]for k in EST],4).reshape(N_ID,6,4,3,2)
    scale=np.array([.45,.57,.67,.92,.55,.9])
    qfit=np.stack([plant.sample(TEST_ID,i)[0]for i in range(N_ID)])
    qnew=np.stack([plant.sample(TEST,i)[0]for i in range(NTEST)])
    ids=np.argsort((((qnew[:,None]-qfit[None,:,:])/scale)**2).sum(-1),1)[:,:NJ]
    table=y[ids].mean(1)
    # For each possible future world average how the inference channel would respond.
    belief=columns(pre[ids]).mean(1)
    unconditional=table.mean(1)  # N,p,b,c
    conditional=np.einsum("nmpbr,nrpbc->nmpbc",belief,table)
    cost=np.stack([np.broadcast_to(unconditional[:,None],conditional.shape),conditional],-2)
    c=cost.argmin(-1)
    predicted=np.take_along_axis(np.broadcast_to(table[:,:,:,:,None,:],cost.shape),c[...,None],-1)[...,0].mean(1)
    # [N,p,b,Cmodel]. Value-aware prefix cannot look up the new pair's feedback.
    action=predicted.argmin(1)
    assert action.shape==(NTEST,len(EST),len(CONTROL))
    save(out/"pre.npz",table=table,value=predicted,choice=action,q0=qnew,training=ids)
    result(dict(parents=NTEST,neighbours=NJ,names=NAMES,scope="MX14 outcome model"))

def conditions(i):
    return float(np.random.default_rng([TEST,i,155]).uniform(550.,1250.))

def prep(start,out):
    obs=[];qs=[]
    for i in range(start,start+SIZE_J):
        k=conditions(i)
        for load in OFFSETS:
            # Only the prefix is evolved here.
            a=many(TEST,i,k,load)
            obs.append(a["x"]);qs.append(a["q0"])
    with np.load(dep("prior")/"pre.npz")as p:
        np.testing.assert_array_equal(p["q0"][start:start+SIZE_J],np.stack(qs)[::2])
    save(out/"history.npz",x=np.stack(obs),q0=np.stack(qs))
    result(dict(roots=SIZE_J,prepared=len(obs)*4))

def read_history():
    h=[np.load(dep(f"h{i}")/"history.npz")for i in range(0,NTEST,SIZE_J)]
    return {k:np.concatenate([d[k] for d in h])for k in ("x","q0")}

@torch.no_grad()
def lock(out):
    setup(SEEDS[0])
    bank=read_history()
    x,q,a=aset(bank)
    preds={"algebra":input_only(bank)[2]}
    for kind in TYPES:
        choices=[]
        for s in SEEDS:
            ck=torch.load(verify(DIR/"offset"/f"{kind}_{s}")/"origin.pt",weights_only=True,map_location="cpu")
            net=Origin(kind,x,q)
            net.load_state_dict(ck["model"]);net.cuda().eval()
            v,w=net(x,q,a)
            choices.append(torch.stack((v,w),1).cpu().numpy()*SCALE+LOC)
        arr=np.mean(choices,axis=0)
        preds[kind]=arr[:,1]
        if kind=="structured":preds["masked"]=arr[:,0]
    # Estimate only after the selected prefix. Other branches are independent counterfactual controls.
    b=np.stack([preds[k] for k in ("masked",*EST)],1).clip([450.,.10],[1450.,1.90])
    b=b.reshape(NTEST,2,4,4,2)
    np.testing.assert_allclose(b[:,:,:,0],np.broadcast_to(b[:,0:1,0:1,0],b[:,:,:,0].shape),rtol=1.e-6,atol=.002)
    b[:,:,:,0]=b[:,0:1,0:1,0]
    # Equal observable tapes must give equal estimates even for paired worlds.
    obs=bank["x"].reshape(NTEST,2,4,18,27)
    same=np.max(abs(obs[:,0]-obs[:,1]),axis=(2,3))<1.e-8
    np.testing.assert_allclose(b[:,0][same],b[:,1][same],atol=.002,rtol=1.e-6)
    b[:,1][same]=b[:,0][same]
    with np.load(dep("prior")/"pre.npz")as h:
        table=h["table"];action=h["choice"]
    # The same measured estimate informs the controller's force readout AND its action comparison.
    mix=columns(b[:,:,:,1:])
    cost=np.einsum("nhpbm,nmpbc->nhpbc",mix,table)
    base=np.broadcast_to(table.mean(1)[:,None],cost.shape)
    value=np.stack([base,cost],-2)
    c=value.argmin(-1)
    assert c.shape==(NTEST,2,4,3,2)
    np.testing.assert_array_equal(c[:,0][same],c[:,1][same])
    save(out/"policy.npz",estimate=b,choices=c,prediction=value,action=action,equal=same)
    result(dict(roots=NTEST,same=same.sum(0).tolist()))

def execute(start,out):
    records=[]
    theta=np.load(dep("lock")/"policy.npz")["estimate"]
    signed=np.load(dep(f"h{start}")/"history.npz")["x"]
    for i in range(start,start+SIZE_J):
        k=conditions(i)
        for side,H in enumerate(OFFSETS):
            scenarios=[object_trial(TEST,i,k,H,suffix)for suffix in ("carry","handover")]
            eta=noise(TEST,i)
            for j in range(4):
                context=observe(scenarios[0],j,eta)
                np.testing.assert_array_equal(context[0],signed[(i-start)*2+side,j])
                for est in theta[i,side,j]:
                    for ctrl in KERNEL:
                        for arm,tr in enumerate(scenarios):
                            z,r,clip=follow(tr,context,eta,*est,ctrl)
                            if arm==0:first=z[:2400]
                            else:np.testing.assert_array_equal(z[:2400],first)
                            records.append(metrics(z,r,clip,*est,(k,H)))
        print(i,len(records),flush=True)
    x=np.stack(records).reshape(SIZE_J,2,4,4,2,2,-1)
    assert np.isfinite(x).all()
    save(out/"outcomes.npz",y=x)
    result(dict(roots=SIZE_J,trials=len(records)))

def plan():
    verify_graph("offset",True)
    jobs={"prior":Task("mx_joint.py",("prior",),files=FILES_J)}
    for i in range(0,NTEST,SIZE_J):
        jobs[f"h{i}"]=Task("mx_joint.py",("prefix",i),("prior",))
    jobs["lock"]=Task("mx_joint.py",("lock",),tuple(jobs),gpu=3300)
    for i in range(0,NTEST,SIZE_J):
        jobs[f"a{i}"]=Task("mx_joint.py",("execute",i),("lock",f"h{i}"))
    jobs["summary"]=Task("mx_jointscore.py",(),tuple(jobs))
    return jobs

if __name__=="__main__":
    p=Path(os.environ["MX_OUT"])
    command=sys.argv[1]
    if command=="prior":prior(p)
    elif command=="prefix":prep(int(sys.argv[2]),p)
    elif command=="lock":lock(p)
    elif command=="execute":execute(int(sys.argv[2]),p)
    else:raise ValueError(command)
