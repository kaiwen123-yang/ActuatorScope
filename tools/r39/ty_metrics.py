"""Outcomes are grouped by independent physical parent. Interaction is a signed contrast on four branches."""
from ty_forecast import np,RULES,MECH,POLICY
from tc_score import paired,holm
EXTRA=RULES+("additive","no_action")
GROUPS=("P1","P2")
POSITIONS=("command_mrad","q_mrad","speed_mrad_s","current_mA","shaft_mNm","force_N","tip_mm")
LABELS=POSITIONS+("rms_mA","rms_mNm","peak_mA","peak_mNm")
TYPES=("level","action","interaction")
TESTS=(("state1","physical1"),("state1","plain1"),("state1","physical4"),("state4","physical4"),
       ("state4","pseudo4"),("state1","partial1"),("renew","state4"),("state0","nominal"),
       ("state1","uncross1"),("state1","latent1"),("state1","additive"),("state1","no_action"))
def extrapolate(x):
    # First axis model, second mechanism, third policy.
    a=x[RULES.index("state1")]
    b=a[:,:1]
    additive=b+(a-b).mean(0,keepdims=True)
    return np.concatenate((x,additive[None],np.broadcast_to(b,a.shape)[None]))
def describe(z,q,y,r):
    # z and q are predictions from all estimators, y and r respectively the real wave and loads.
    x=extrapolate(z);b=extrapolate(q)
    gains=[]
    for choices in (slice(1,3),slice(3,5)):
        def errors(a,w):
            absolute=a[:,:,choices]-w[None,:,choices]
            base=a[:,:,:1]-w[None,:,:1]
            change=absolute-base
            return np.stack((absolute,change,np.broadcast_to(change[:,1:2]-change[:,0:1],change.shape)),1)
        e=errors(x,y);c=errors(b,r)
        assert e.shape==(len(EXTRA),3,2,2,24,34)
        # Use only the evaluated phase. Do not count the committed prefix as predicted outcomes.
        def slices(a):
            return np.abs(a).mean(tuple(range(2,a.ndim)))
        out=[1.e3*slices(e[...,j:j+6])for j in range(0,30,6)]+[slices(e[...,30]),
             1.e3*slices(np.linalg.norm(e[...,31:34],axis=-1))]
        out.extend([1.e3*slices(c[...,j:j+6])for j in range(0,24,6)])
        gains.append(np.stack(out,-1))
    flags=b-b[:,:,:1]>1.e-7
    truth=r-r[:,:1]>1.e-7
    hi=r>1.05*r[:,:1]+1.e-7
    def risk(lo,up):
        val=flags[:,:,lo:up];target=truth[:,lo:up][None];large=hi[:,lo:up][None]
        arr=[val&target,val&~target,~val&target,val&large,~val&large]
        return np.stack([a.sum((1,2,3))for a in arr],-1)
    return np.stack(gains,1),np.stack([risk(1,3),risk(3,5)],1)
def tables(z,events,pop):
    assert z.shape==(len(pop),len(EXTRA),2,3,len(LABELS)) and np.isfinite(z).all()
    root,i=np.array(pop).T;idx=np.arange(len(pop))
    rows=[];people=[];risks=[];relations=[];primary=[]
    for j,kind in enumerate(GROUPS):
        for h,k in enumerate(EXTRA):
            tp,fp,fn,hp,hn=events[:,h,j].sum(0)
            risks.append(dict(policy=kind,rule=k,events=int(tp+fn),same=int(tp),false=int(fp),
                 missed=int(fn),high_events=int(hp+hn),high_same=int(hp),high_missed=int(hn)))
            for t,key in enumerate(TYPES):
                values=z[:,h,j,t]
                rows.append(dict(policy=kind,rule=k,level=key,n=len(pop),**dict(zip(LABELS,values.mean(0)))))
            if k in ("physical1","physical4","state1","state4","plain1","renew"):
                for u,(s,b)in enumerate(pop):
                    people.append(dict(root=s,parent=b,policy=kind,rule=k,**{
                      TYPES[t]+"_"+LABELS[l]:round(float(z[u,h,j,t,l]),8)for t in (0,1,2)for l in (4,5)}))
        for a,b in TESTS:
            for t,kind2 in enumerate(TYPES):
                for col in ("shaft_mNm","force_N","speed_mrad_s","peak_mA"):
                    l=LABELS.index(col)
                    d=z[:,EXTRA.index(b),j,t,l]-z[:,EXTRA.index(a),j,t,l]
                    row=dict(policy=kind,left=a,right=b,level=kind2,metric=col,**paired(d,idx,root,True))
                    relations.append(row)
                    if col=="shaft_mNm"and kind2=="action"and (a,b)in TESTS[:2]:primary.append(row)
    assert len(primary)==4
    holm(primary)
    return dict(errors=rows,parents=people,tests=relations,risk=risks)
