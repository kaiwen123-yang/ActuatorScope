"""Regenerate DX30 measured histories and add only the legal local drive-response directions.
For every measured, filter and task column the original float32 record must remain bit-identical.
"""
from mx_dxchallenge import *
from dx_split import *
RERUN_FILES=CH_FILES+SPLIT_FILES+("mx_dxchallenge.py",DIR/"dxchallenge/summary/done.json",
                DIR/"dxduoscore/summary/done.json")
def add_columns(original,z,j,kind):
    tr=setting(original,kind);ref=tr["ref"]
    m=SplitObserver(tr,z,j)
    low=Delayed(tr,z,j,"static",None,ALT_S)
    o=tr["sim"];o.restore(tr["initial"])
    last=ref["last"].copy();I=0.
    kt=o.args[0][24:30].copy();factor=np.array([1.06,.94,1.06,.94,1.06,.94])
    main=[];extras=[]
    try:
        for k in range(LC):
            if k==CH_AT and kind=="conversion":o.args[0][24:30]=kt*factor
            y=o.x[OBS]+tr["noise"][k]
            if kind=="sensor"and k>=CH_AT:y[6:]*=factor
            v=m.read(k,y,last,I)
            main.append(dict(x=v["x"],prior=v["base"],baseline=v["mechanics"][:6]))
            extras.append(dict(split=v["split"],aux=v["aux"],tare=ref["amp0"],signal=y[6:]))
            if kind=="reference":
                f,p=static_force(tr["geo"],low.pair,m.m,y)
                last,I,_=policy(ref,k,y[:6],p,last,f,I,NORMAL_GAIN)
            else:
                last,_,_=low.act(k,y);I=low.integral
            o.step(last,tr["real"][k*50:(k+1)*50])
    finally:o.args[0][24:30]=kt
    return pack(main),pack(extras)

def reissue(first,out):
    history=verify(DIR/f"dxchallenge/p{first}")
    with np.load(history/"legal.npz")as a:prior=dict(a)
    result0=[];columns=0
    for i in range(first,first+BLOCK_CH):
        h=common(CH_SEED,i,0);kind=C_DRIVER[i%4]
        tr=trial(CH_SEED,i,kind,"linear",shared=h)
        z,j=calibrate(tr)
        more=[]
        for m,name in enumerate(B_CASES):
            task=tr
            if name=="spatial":task=trial(CH_SEED,i,kind,"spatial",shared=h)
            if name in ("weak","strong"):
                task=trial(CH_SEED,i,kind,"linear",strength=1. if name=="weak"else 3.,shared=h)
            x,v=add_columns(task,z,j,name)
            for key,values in x.items():
                assert values.astype("f").tobytes()==prior[key][i-first,m].tobytes()
                columns+=int(values.size)
            more.append(v)
        result0.append(pack(more));print(i,flush=True)
        plant.robot.cache_clear()
    arrays=pack(result0)
    assert all(np.isfinite(v).all()for v in arrays.values())
    save(out/"extras.npz",**{k:v.astype("f")for k,v in arrays.items()})
    result(dict(first=first,n=BLOCK_CH,checked=columns))
def plan():
    for k in ("dxchallenge","dxduoscore"):verify_graph(k,True)
    jobs={f"p{i}":Task("mx_dxretake.py",(i,),files=RERUN_FILES)for i in range(0,CH_N,BLOCK_CH)}
    jobs["summary"]=Task("mx_dxretake.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":
        n=sum(json.loads((dep(k)/"result.json").read_text())["checked"]for k in json.loads(os.environ["MX_DEPS"]))
        result(dict(n=CH_N,root=CH_SEED,same_float32=n,packets=CH_N*len(B_CASES)*LC,cases=B_CASES))
    else:reissue(int(op),out)
