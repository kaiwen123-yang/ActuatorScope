"""B propagates an exact shared open prefix and its own quantized, policy-dependent continuations."""
from base39 import *
import torch as t
import alias_features39 as inputs
import alias_flow39 as flow
import alias_model39 as models
import alias_labels39 as labels
import dual_data39 as data
import joint39 as backbone
from latent_predict38 import tensor,setup
from dual_data39 import D,PILOT,CAL,TEST,TASKS,K,u
from alias_flow39 import ct,fcntl,sp,lru_cache,laws37 as laws

MODELS=("pair","direct","nodiff","equal","single")
FITTED=models.F/"state/fitted.json"
SPLIT=D/"input/split.json"


def code():
    src=flow.source()
    a="if(feedback){\n            const float *a=laws"
    assert src.count(a)==1 and src.count("int alias_effect(")==1
    # Never touch a prescribed command before the decision point. The first
    # continuation action sees the measurement generated at the last open step.
    return src.replace(a,a.replace("feedback","feedback && t>=8")).replace("int alias_effect(","int dual_effect(")


@lru_cache(None)
def kernel():
    arch="sm_"+''.join(map(str,t.cuda.get_device_capability()))
    s=code()
    lib=D/"kernel"/("commit_"+hashlib.sha256((s+arch).encode()).hexdigest()[:22]+".so")
    with (D/"kernel/compile.lock").open("a")as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.exists():
            path=lib.with_suffix(".cu")
            tmp=lib.with_suffix(".part")
            path.write_text(s)
            sp.run([os.getenv("NVCC","/usr/local/cuda/bin/nvcc"),"-arch="+arch,"--fmad=false",
                    "-Xcompiler","-fPIC","-std=c++17","-O3","-shared",str(path),"-o",str(tmp)],check=True)
            tmp.replace(lib)
    f=ct.CDLL(str(lib)).dual_effect
    f.restype=ct.c_int
    f.argtypes=[ct.c_int]*5+[ct.c_void_p]*10
    return f


def source():
    return {**models.recipe(),**data.source(),**signed(__file__,labels.__file__),
               "dual_kernel":hashlib.sha256(code().encode()).hexdigest()}


def meta(m):
    assert m in MODELS
    return dict(training=sha(FITTED),split=sha(SPLIT),method=m,source=source())


def run(z,last,plans,y,goal):
    n=len(z)
    assert z.shape==(n,2,32) and plans.shape==(n,7,8) and last.shape==(n,)
    assert y.shape==(n,3) and goal.shape==(n,28) and n<=192
    offset=tensor(labels.menu())
    a=t.cat((plans[:,:,None].expand(-1,-1,17,-1),offset[None,None].expand(n,7,-1,-1)),3)
    assert a.shape==(n,7,17,28)
    args=[v.contiguous()for v in (z,last,a,y,goal,laws.config((laws.CONTINUE,)*119,z.device))]
    out=z.new_empty(n,7,17,2,28,11)
    assert all(v.dtype==t.float32 and v.is_cuda and v.device==z.device for v in (*args,out))
    rc=kernel()(n,119,2,28,1,*[v.data_ptr()for v in args],out.data_ptr(),None,None,
                t.cuda.current_stream(z.device).cuda_stream)
    if rc:
        raise RuntimeError(rc)
    assert t.equal(out[:,:,0],out[:,:,1])
    assert t.equal(out[:,:,:,:,:9],out[:,:,:1,:,:9].expand(-1,-1,17,-1,-1,-1))
    assert t.equal(out[:,:,:,:,:8,0],plans[:,:,None,None,:].expand(-1,-1,17,2,-1))
    return out


def replay(z,last,plans,y,goal,seq):
    n=len(z)
    # Separate implementation of the controller plus original open-loop kernel for each assumed mechanism.
    unit=y.new_tensor(data.UNIT)
    params=laws.config((laws.CONTINUE,),y.device)
    offset=tensor(labels.menu())
    wrong=0.
    for w in range(2):
        trace=seq[:,:,:,w]
        cmd=trace[...,0].contiguous()
        raw=flow.rollout(z[:,w:w+1],last,cmd.flatten(1,2))[:,:,0].reshape_as(trace)
        assert t.equal(raw,trace)
        first=flow.rollout(z[:,w:w+1],last,plans)[:,:,0]
        assert t.equal(first,trace[:,:,0,:8])
        for j in range(8,28):
            prior=(trace[:,:,:,j-1,1:4]/unit).round()*unit
            proposal,_=laws.action(prior,goal[:,None,None,j],0.,cmd[:,:,:,j-1],params,offset[:,j-8])
            wrong=max(wrong,float(abs(cmd[:,:,:,j]-proposal).max()))
    assert wrong<2.e-7,wrong
    return wrong


def weights(seed,name,pilot=False):
    token=read(OUT/"state"/f"forcefit{seed}_{name}.json")
    f,_,m=models.files(name,seed)
    assert token["files"][str(f.relative_to(OUT))]==sha(f)
    assert token["files"][str(m.relative_to(OUT))]==sha(m)
    if not pilot:
        assert read(FITTED)["weights"][f.stem]==sha(m)
    inputs.signature(seed)
    return backbone.fetch("joint",seed),models.fetch(name,seed)


def predict(net,branch,fit,x,check=False):
    assert set(x)=={"cmd","packet","ref","plan"}
    assert x["cmd"].shape[1:]==(160,)and x["packet"].shape[1:]==(160,3)
    v=inputs.extract(net,fit,x["cmd"],x["packet"],x["ref"])
    p,_,rho,fast,_=branch.revise(models.features(v))
    z,w=branch.hypotheses(v["state"],p,rho,fast)
    if z.size(1)==1:
        assert branch.kind=="single"
        z=z.expand(-1,2,-1).contiguous()
    plans=tensor(x["plan"])
    seq=run(z,v["last"],plans,v["observed"],v["goal"])
    if check:
        gap=replay(z,v["last"],plans,v["observed"],v["goal"],seq)
        print(branch.kind,"replay error",gap,flush=True)
    price=backbone.metrics(seq,v["goal"]).transpose(2,3)
    assert price.shape==(len(z),7,2,17,9)
    if branch.kind=="single":
        assert t.equal(seq[:,:,:,0],seq[:,:,:,1])
    first=seq[:,:,0,:,:8]
    # A 160-cut prediction of the physical state at 168. No real new packet has been read.
    return dict(trajectory=price,mean=first[...,1:4],end=first[...,-1,4:7],
                prior=p[:,0],amplitude=rho,current=fast[:,2])


def subset(a,ix):
    return {k:v[ix]for k,v in a.items()}


@t.inference_mode()
def infer(tag,name,x,fit,check=False):
    is_pilot=tag==PILOT
    assert set(fit)=={"fit_param","fit_normalized","fit_residual","fit_score"}
    assert set(x)=={"cmd","packet","ref","plan"}
    seed=np.full(len(x["cmd"]),6101,dtype=int) if is_pilot else u.assign(tag)
    out={}
    for s in np.unique(seed):
        use=np.flatnonzero(seed==s)
        # Exact duplicate visible inputs have one computation. Group membership,
        # simulator parameters and intervention labels never enter this key.
        history=np.column_stack([a[use].reshape(len(use),-1)for a in (*x.values(),*fit.values())])
        _,unique,undo=np.unique(history,axis=0,return_index=True,return_inverse=True)
        owners=use[unique]
        net,model=weights(int(s),name,is_pilot)
        parts=[]
        for j in range(0,len(owners),128):
            ix=owners[j:j+128]
            values=predict(net,model,subset(fit,ix),subset(x,ix),check=check)
            parts.append({k:a.cpu().numpy()for k,a in values.items()})
        for k in parts[0]:
            a=np.concatenate([w[k]for w in parts])[undo.ravel()]
            if k not in out:
                out[k]=np.empty((len(seed),*a.shape[1:]),a.dtype)
            out[k][use]=a
    for a in out.values():
        assert np.isfinite(a).all()
    return out


def files(tag,m):
    f=D/"decision"/f"world_{tag}_{m}.npz"
    return [f,f.with_suffix(".json")]


def produce(tag,m):
    setup()
    before=meta(m)
    ledger=read(SPLIT)["groups"][tag]
    assert ledger["data"]==sha(data.paths(tag)[-1])
    assert ledger["calibration"]==sha(data.cpaths(tag)[-1])
    values=infer(tag,m,data.get(tag),data.fit(tag))
    assert before==meta(m)
    f,r=files(tag,m)
    save(f,**values)
    write(r,dict(tag=tag,signature=before,model=sha(f)))
    print(tag,m,len(values["prior"]),flush=True)


def fetch(tag,m):
    f,r=files(tag,m)
    assert read(r)==dict(tag=tag,signature=meta(m),model=sha(f))
    return load(f)


def pilot():
    setup()
    x,fit=data.get(PILOT),data.fit(PILOT)
    same=np.logical_and.reduce([(v[::2]==v[1::2]).reshape(len(v)//2,-1).all(1)for v in (*x.values(),*fit.values())])
    report=[]
    for m in MODELS:
        part=infer(PILOT,m,x,fit,check=True)
        idx=np.roll(np.arange(len(x["cmd"]))[::-1],11)
        shuffle=infer(PILOT,m,subset(x,idx),subset(fit,idx))
        for k,a in part.items():
            np.testing.assert_array_equal(a[idx],shuffle[k])
            np.testing.assert_array_equal(a[::2][same],a[1::2][same])
        save(files(PILOT,m)[0],**part)
        report.append(dict(name=m,parents=len(idx)//2,shared=int(same.sum()),replayed=(len(idx)-int(same.sum()))*7*2*17,
                          shape=list(part["trajectory"].shape),exact=True))
    write(D/"report/dual_pilot.json",dict(records=report,source=source()))


if __name__=="__main__":
    if sys.argv[1]=="pilot":
        pilot()
    else:
        produce(sys.argv[1],sys.argv[2])
