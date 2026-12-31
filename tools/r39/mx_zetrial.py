"""Fresh systems, measured-subspace update in all 234 coordinates, and a short nonlinear repair.
Test split is not used for initialization, feature scaling or action selection."""
from mx_zxtrial import *
from zp_move import feasible
from ze_expand import EXP,anchored,candidates,factors,expand
from mx_zxtrial import XF,precommit,gate_model,load_B,load_C,belief
from zf_retract import inspect,repair,verify_trials
from zl_tangent import cost,rows
from mx_ztfit import predict
from zv_fast import build
from zs_basis import full
ROOT=(4160031,4160032)
SYSTEMS=tuple((r,i)for r in ROOT for i in range(72))
ARMS=("hold","nr","wide","reduced","expand","shrink","early","transfer","span","unscaled","equal","prior",
      "missing","confidence","tangent","without_goal","winner","nocross_B","nocross_C","nocross","gru","noresponse",
      "nodecision","weakest","fifth","reduce65","J5_65","exposed","expand65","weak65","transfer65")
EF=EXP+XF+("zf_retract.py","mx_zetrial.py")
def cross(x,b,model):
    # Use the old tangent hold forecast to weight the new trajectory response for smooth rows only.
    q=predict(build(x),model,keep_response=True)
    v=x["corrected"];J=rows(v).reshape(30,-1)@q["W"][0,0].reshape(-1,60).astype(float)
    _,g=full(x["h"],x["past"],cost(v),J)
    A=b["G"].copy();ids=np.r_[0:4,6:18]
    A[ids]=g[ids]
    return dict(b,G=A)
def adjust_motor(ctx,z):
    if not z.any():return z,z,-1
    info=inspect(ctx,z)
    base=ctx[-1]["base"][[0,3,1,2],6:18]
    delta=verify_trials(ctx,z[None])[0,:,6:18]
    # The least predicted margin among local RMS costs. This uses no outcome of the real plant.
    worst=int(np.argmax((delta/np.maximum(base,.001)).max(0)))+6
    a,_=repair(ctx,z,info,(worst,),.60)
    b,_=repair(ctx,z,info,(10,),.60)if worst!=10 else (a,None)
    return a,b,worst
def retract65(ctx,z,axis=10):
    # Scale before re-solving. If the scale itself is not admissible, retain the old action.
    if not z.any():return z,z,False
    initial=z*.65
    q=verify_trials(ctx,np.stack([z,initial]))
    if not feasible(q[1].max(0)):return z,z,False
    actuator=axis
    if axis is None:
        # Most exposed motor RMS row from the estimated trajectory, without access to the real plant.
        base=ctx[-1]["base"][[0,3,1,2],6:18]
        actuator=int(np.argmax((q[1,:,6:18]/np.maximum(.001,base)).max(0)))+6
    new=initial
    for _ in range(4):
        v,stats=repair(ctx,new,inspect(ctx,new),(actuator,),.60)
        if not stats["move"]:break
        new=v
    # The trigger for the optional high-opportunity controller uses predicted gain before repair.
    exposed=bool((-q[0,:,1]).min()>.01)
    return initial,new,exposed
def policy_e(s,m,w,r,i,nets,reader,gate,F,C):
    take,_,history=precommit(s,m,w,r,i,gate);tap=2*int(take[-1])
    a0,d0,ps=nominal(s,m,w,r,i)
    nr=old(a0,ps,m)[0]
    a,d=collect(s,m,w,r,i,tap)if tap else (a0,d0)
    np.testing.assert_array_equal(history,before(d)[0])
    ctx,H=anchored(a,d,nets,reader);x=ctx[-1]
    B={k:Bforecast(x,t)for k,t in F.items()if k!="timing"}
    B["transfer"]=cross(x,B["coupled"],F["coupled"])
    X=cdata(x);c={k:Cforecast(X,t)for k,t in C.items()if k in ("joint","forecast","nocross","recurrent")}
    acts=candidates(ctx,H,B,c)
    weak,fifth,h=adjust_motor(ctx,acts["expand"])
    reduced65,fix,high=retract65(ctx,acts["reduced"])
    adjusted,dynamic,_=retract65(ctx,acts["expand"],None)
    _,transfer,_=retract65(ctx,acts["transfer"],10)
    policies=dict(hold=np.zeros_like(nr),nr=nr,**acts,weakest=weak,fifth=fifth,reduce65=reduced65,
                  J5_65=fix,exposed=fix if high else acts["reduced"],expand65=adjusted,weak65=dynamic,
                  transfer65=transfer)
    assert tuple(policies)==ARMS
    u=np.stack(list(policies.values()));active=np.full(len(ARMS),tap,dtype=int);active[:2]=0
    assert np.isfinite(u).all()and abs(u).max()<=.005001
    assert not np.delete(u,[ARMS.index(k)for k in ("nr","early")],axis=0)[:,:5].any()
    U,V,P,Q=factors()
    k=expand(H[0],B["coupled"]["G"])
    error=np.array([abs(k@U-B["coupled"]["G"]).max(),abs((k-H[0])@Q).max()])
    z=u.reshape(len(u),-1);power=(z*z).sum(-1)
    fraction=((z@Q)**2).sum(-1)/np.maximum(1.e-22,power)
    return dict(move=u,tap=active,axis=h,original=d0["cmd"],selected=d["cmd"],fraction=fraction,errors=error)
def seal_all(r,i,out):
    m,ws,n,prior,price,F,C=setup();s=sw_sample(r,i)
    q=packseq([policy_e(s,m,w[0],r,i,n,prior,price,F,C)for w in ws])
    np.savez(out/"design.npz",**q)
    result(dict(r=r,i=i,arms=ARMS))
def play(r,i,out):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    d=dict(np.load(dep(tag(r,i))/"design.npz"));y=[];calls=0
    for j,w in enumerate(ws):
        subrows=[]
        for rep in (0,1):
            for den in (2,4):
                shared={};memo={};row=[]
                for k,(tap,u)in enumerate(zip(d["tap"][j],d["move"][j])):
                    key=int(tap),u.tobytes()
                    if key not in memo:
                        q=episode(s,m,w[0],r,i,int(tap),wrap(u),sub=den,rep=rep);calls+=1
                        if den==2:np.testing.assert_array_equal(q["cmd"][:25],d["selected"if tap else "original"][j])
                        if ARMS[k]not in ("nr","early"):
                            if tap in shared:np.testing.assert_array_equal(shared[tap],q["cmd"][:30])
                            else:shared[tap]=q["cmd"][:30]
                        memo[key]=q["y"]
                    row.append(memo[key])
                subrows.append(row)
        y.append(subrows)
    assert np.isfinite(y).all()
    np.savez(out/"test.npz",y=y)
    result(dict(r=r,i=i,calls=calls))
def close_e(out):
    y=[];poses=[];authority=[];xes=[];count=0;tap=0;err=[]
    for r,i in SYSTEMS:
        h=tag(r,i);p=dep(h);q=dep("act"+h)
        a=np.load(p/"design.npz")
        y.append(np.load(q/"test.npz")["y"]);count+=json.loads((q/"result.json").read_text())["calls"]
        authority.append(abs(a["move"]).max((2,3)));poses.append(a["fraction"]);xes.extend(a["axis"].tolist())
        tap+=int((a["tap"][:,ARMS.index("expand")]>0).sum());err.append(a["errors"])
    y=np.stack(y);poses=np.stack(poses);amp=np.stack(authority)
    contrasts=[("expand",k)for k in ARMS if k not in ("hold","expand")]
    contrasts.extend([("J5_65","reduced"),("J5_65","reduce65"),("weak65","expand65"),("exposed","reduced")])
    s=tables(out,"field",y,ARMS,contrasts,{"all":list(range(1,len(ARMS))),
        "main":[ARMS.index("expand")],"same_clock":[j for j,k in enumerate(ARMS)if k not in ("nr","early","hold")]})
    adjust(out,"e3");rows=[];examples=[];flags=joint_contact(y,y[:,:,:,:1])
    for j,t in enumerate(ARMS):
        ok=amp[:,:,j]>1.e-10;J=flags["joint"][:,:,:,j]
        rows.append(dict(method=t,n=144,nonzero=int(ok.sum()),active_parents=int(ok.any(1).sum()),
            edited_all=int(ok.all(1).sum()),outside=float(poses[:,:,j][ok].mean())if ok.any()else "",
            peak_ref_mrad=float(amp[:,:,j].max()*1000.),first=int(J[:,0,0].sum()),four=int(J[:,0].all(1).sum()),
            all12=int(s["joint"][:,j].sum())))
        for h in np.flatnonzero(s["joint"][:,j]):
            r,i=SYSTEMS[h];gain=y[h,:,:,0,1]-y[h,:,:,j,1]
            examples.append(dict(root=r,parent=i,method=t,large=int(s["large"][h,j]),min_N=gain.min()))
    export(out/"power.csv",rows)
    if examples:export(out/"examples.csv",examples)
    result(dict(parents=144,roots=ROOT,logical=144*12*len(ARMS),calls=count,pulses=tap,
      targets=np.bincount(np.array(xes)+1,minlength=19).tolist(),gap=np.max(err,(0,1)).tolist()))
def plan():
    jobs={}
    for r,i in SYSTEMS:
        h=tag(r,i)
        jobs[h]=Task("mx_zetrial.py",("lock",r,i),files=EF)
        jobs["act"+h]=Task("mx_zetrial.py",("play",r,i),(h,))
    jobs["summary"]=Task("mx_zetrial.py",("report",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="report":close_e(out)
    else:dict(lock=seal_all,play=play)[op](int(sys.argv[2]),int(sys.argv[3]),out)
