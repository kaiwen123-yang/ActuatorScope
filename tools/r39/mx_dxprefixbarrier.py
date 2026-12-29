"""Already irreversible before any new motion can matter. Future tracking and load optimistically cost zero."""
from dx_prefixbarrier import *
PB_LABELS=("any","tracking","position","contact","load","current_rms","shaft_rms","current_peak","shaft_peak")

def prefix_block(first,out):
    models=bank_models()
    samples=[]
    for i in range(first,first+PB_B):
        sample=sw_sample(PB_SEED,i)
        states=[];metrics=[];check=[];pred=[]
        for name in PB_NAMES:
            for shift in JOINT_FACTORS:
                for sub in (2,4):
                    m,p,g,k,o,path=run_prefix(sample,models,name,shift,sub)
                    states.append(p);metrics.append(m);check.append(g);pred.append(k)
        plant.robot.cache_clear()
        d=(len(PB_NAMES),3,2)
        samples.append(dict(prefix=np.array(states).reshape(*d,65,40),actual=np.array(metrics).reshape(*d,41),
                    errors=np.array(check),labels=np.array(pred).reshape(*d)))
        print(i,flush=True)
    a=pack(samples)
    # Physical results through 1000 ms must be identical before changing the servo loop.
    np.testing.assert_array_equal(a["prefix"][:,:,0,:,:21],a["prefix"][:,:,1,:,:21])
    np.testing.assert_array_equal(a["prefix"][:,:,0,:,:21],a["prefix"][:,:,2,:,:21])
    save(out/"prefix.npz",**a)
    result(dict(n=PB_B,error=float(a["errors"].max()),runs=int(a["errors"].size)))

def summary_prefix(out):
    data=[dict(np.load(dep(f"p{i}")/"prefix.npz"))for i in range(0,PB_N,PB_B)]
    merge=lambda k:np.concatenate([d[k]for d in data])
    actual=merge("actual");prefix=merge("prefix")
    rows=[];summary=[];axis=[]
    for j,name in enumerate(PB_NAMES):
        for k,ref in enumerate(PB_NAMES):
            tape=prefix[:,j];full=actual[:,k]
            q=block_state(tape,full).any(2)
            first=np.where(q[...,0].any(-1),q[...,0].argmax(-1)*50,3250)
            for h,ms in enumerate(PB_TIMES):
                flags=q[:,:,h,:]
                assert (first<=ms).sum()==flags[...,0].sum()
                rows.append(dict(method=name,reference=ref,ms=ms,n=PB_N,conditions=PB_N*3,
                          **dict(zip(PB_LABELS,flags.sum((0,1))))))
            delta=tape[:,:,:,25,16:]-full[...,16:40]
            mask=(delta>PB_EPS).any(2)
            for z,label in enumerate(PB_LABELS[5:]):
                b=mask[...,6*z:6*z+6]
                axis.append(dict(method=name,reference=ref,group=label,ms=1250,conditions=int(b[...,0].size),
                    **{"axis"+str(i+1):int(b[...,i].sum())for i in range(6)}))
            summary.append(dict(method=name,reference=ref,n=PB_N,conditions=int(first.size),
                by_700=int((first<=700).sum()),by_950=int((first<=950).sum()),by_1000=int((first<=1000).sum()),
                by_1250=int((first<=1250).sum()),by_1350=int((first<=1350).sum()),
                by_2300=int((first<=2300).sum()),final_possible=int((first>3200).sum())))
            exact=joint_contact(actual[:,j,:,:,:40],actual[:,k,:,:,:40])["joint"].all(2)
            np.testing.assert_array_equal(first>3200,exact)
    export(out/"history.csv",rows);export(out/"bound.csv",summary);export(out/"channels.csv",axis)
    result(dict(n=PB_N,seed=PB_SEED,episodes=int(np.prod(actual.shape[:-1])),
           max_error=float(merge("errors").max()),grid_ms=50,tolerance=PB_EPS,comparisons=len(rows)))

def plan():
    verify_graph("dxvalueaudit",True)
    jobs={f"p{i}":Task("mx_dxprefixbarrier.py",(i,),files=PB_FILES)for i in range(0,PB_N,PB_B)}
    jobs["summary"]=Task("mx_dxprefixbarrier.py",("summary",),tuple(jobs))
    return jobs

if __name__=="__main__":
    k=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if k=="summary":summary_prefix(out)
    else:prefix_block(int(k),out)
