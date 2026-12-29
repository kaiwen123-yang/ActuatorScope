"""Necessary conditions on the immutable prefix, and execution around the actual feedback reference."""
from dx_banked import *
PB_FILES=tuple(dict.fromkeys(BANK_FILES+("dx_prefixbarrier.py","mx_dxbanktest.py","mx_dxvalueaudit.py",
                              DIR/"dxvalueaudit/summary/done.json")))
PB_SEED=4019641
PB_N=96
PB_B=2
PB_NAMES=("reserved","pulse","local","positive")
PB_TIMES=tuple(range(0,3201,50))
PB_EPS=1.e-7

def cumulative_lower(record,ref):
    """Free disposal of all future cost, useful as a mathematical lower bound only."""
    v=record[0];goal=ref["request"]
    assert len(v)==MSEC==3200 and len(ref["request"])==MSEC
    f=v[:,50];err=f-goal[:,3]
    pos=np.linalg.norm(v[:,44:46]-goal[:,:2],axis=1)*1000.
    slide=(np.arange(MSEC)>=1000)&(np.arange(MSEC)<2300)
    x=np.column_stack((err,slide*err,pos,slide*pos,v[:,24:30],v[:,32:38]))
    n=np.full(16,MSEC);n[[1,3]]=1300
    sums=(x*x).reshape(LC,50,16).sum(1).cumsum(0)
    peak=np.column_stack((v[:,57],np.where(np.arange(MSEC)>=2900,f,0.),v[:,59:71]))
    hi=np.maximum.accumulate(peak.reshape(LC,50,14).max(1),axis=0)
    loss=(slide&(f<.10)).reshape(LC,50).sum(1).cumsum()/1300.
    p=np.zeros((LC+1,40))
    p[1:,np.r_[0:4,16:28]]=np.sqrt(sums/n)
    p[1:,np.r_[4:6,28:40]]=hi
    p[1:,6]=loss
    assert np.min(np.diff(p,axis=0))>=-1.e-15
    full=evaluate_contact(ref,record)
    idx=np.r_[0:7,16:40]
    error=abs(p[-1,idx]-full[idx]).max()
    assert error<1.e-9,error
    return p,float(error)

def run_prefix(sample,models,role,shift,density,action=None,barrier=True):
    tr,z,j,sign=sample
    probe=role=="pulse"
    inner="main"if role in ("reserved","pulse")else role
    agent=PilotSwitch(tr["d"]["q"],tr["geo"],tr["tape"],z,j,models[0],probe,inner,False)
    env=LoadDependent(tr,drive_switch(tr,shift),density)
    records=[];cmd=[];pressure=[];inst=[];flags=[];edit=[]
    try:
        for k in range(LC):
            y=env.sensed(k)
            if k==0:agent.start_step(y,tr["d"]["m0"],sign)
            u,f,s,lim=agent.step(k,y)
            if k==24:
                evidence=agent.evidence()
                choice=int(select_shift(evidence,models[2]))
            if action is not None:lim=agent.amend(k,y,action,lim)
            records.append(env.advance(k,u))
            cmd.append(u);inst.append(f);pressure.append(s);flags.append(lim)
            edit.append(action is not None and 24<=k<LC-1 and abs(action[k-19]).max()>1.e-10)
    finally:env.reset_parameters()
    path=np.stack(cmd);v=np.vstack(records)
    assert abs(np.diff(path,axis=0)).max()<.02500001 and abs(path-agent.ref["q"]).max()<.12000001
    state=(v,np.array(pressure),np.r_[False,flags[:-1]],np.r_[False,edit[:-1]],path)
    score=np.r_[evaluate_contact(agent.ref,state),rms(v[::50,50]-np.asarray(inst))]
    if barrier:lower,error=cumulative_lower(state,agent.ref)
    else:lower,error=None,None
    return score,lower,error,choice,evidence,path

def block_state(lower,base):
    diff=lower-base[...,None,:40]
    axes=(diff[...,16:]>PB_EPS)
    x=(diff[...,:2]>=-PB_EPS).any(-1)
    y=(diff[...,2:4]>PB_EPS).any(-1)
    z=(diff[...,4:7]>PB_EPS).any(-1)
    over=axes.any(-1)
    q=x|y|z|over
    direct=joint_contact(lower,base[...,None,:40])
    np.testing.assert_array_equal(q,~direct["joint"])
    assert (np.diff(q.astype(int),axis=-1)>=0).all()
    return np.stack((q,x,y,z,over,axes[...,:6].any(-1),axes[...,6:12].any(-1),
                         axes[...,12:18].any(-1),axes[...,18:].any(-1)),axis=-1)
