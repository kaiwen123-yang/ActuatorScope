"""Recompute missing gain-zero menu entries only. Reuse all passed receipts from the original graph.
A blinded decision can choose a different gain bank, so its menu upper bound must also be blinded.
"""
from mx_kvcauses import *
from mx_flow import summary,digest
ORIG=DIR/"kvcauses"
def extra(i,m,w):
    k=str(i//2*2);j=i%2
    z={name:a[j]for name,a in np.load(verify(ORIG/("d"+k))/"menus.npz").items()}
    y=np.load(verify(ORIG/("t"+k))/"data.npz")["y"][j]
    s=sw_sample(ROOT_CAUSE,i)
    table=[];runs=0;matches=0
    for r,(update,pulse)in enumerate(SETTINGS):
        idx=r*len(CHOICES)
        stdmoves=z["moves"][r]
        changes=np.flatnonzero((stdmoves[0]!=stdmoves[1]).any((-1,-2)))
        if len(changes):
            assert (i,r)==(5,1)and list(changes)==[CHOICES.index("strict")]
            np.testing.assert_array_equal(z["keys"][r,:,CHOICES.index("strict"),1],[0,2])
        if (z["h"][r]==0).all():
            table.append(y[:,:,idx+CHOICES.index("slot1"):idx+len(CHOICES),:40]);continue
        pre,h,latest,packet=past(s,m,w,i,update,pulse,2)
        np.testing.assert_array_equal(pre,z["cmd"][r,0])
        cut,prefix,_=packet
        info,col=model_info(cut,m[1]["fuse"],m[3],0)
        dirs=directions(info,col,prefix)
        # Same search as bank() but with one hypothesis. No need to regenerate the two rejected banks.
        moves=[np.zeros((44,6))]
        for v in dirs:
            best=0.;selected=moves[0]
            for step in FD_RATIOS:
                if abs(v).max()<=1.e-10:break
                score=np.inf
                for q in info:
                    b=extend(q["output"],prefix)
                    a=extend(replay_horizon(q["estimate"],v*step)["y"],prefix)
                    if not qualifies(a,b):break
                    score=min(score,float(b[1]-a[1]))
                else:
                    if score>best:best=score;selected=v*step
            moves.append(selected)
        for j0 in range(2):
            for key in ("no_class","no_new"):
                pos=CHOICES.index(key)
                hyp,slot=z["keys"][r,j0,pos];assert hyp==0
                np.testing.assert_array_equal(moves[slot],stdmoves[j0,pos]);matches+=1
        vals=[]
        for move in moves[1:]:
            equal=np.flatnonzero((stdmoves==move).all((0,2,3)))
            if len(equal):
                vals.append(y[:,:,idx+equal[0],:40]);continue
            allv=[]
            for rep in (0,1):
                for e,sub in enumerate((2,4)):
                    a=episode(s,m,w,ROOT_CAUSE,i,rep,sub,update,pulse,forced=move)
                    np.testing.assert_array_equal(a["cmd"][:25],z["cmd"][r,e])
                    allv.append(a["y"][:40]);runs+=1
            vals.append(np.array(allv).reshape(2,2,40))
        table.append(np.stack(vals,axis=2))
    plant.robot.cache_clear()
    return dict(y=np.stack(table,axis=2),calls=runs,checks=matches)
def close(out):
    def load(k,file):
        items=[dict(np.load(dep(k+str(i))/(file+".npz")))for i in range(0,C_N,2)]
        return {p:np.concatenate([a[p]for a in items])for p in items[0]}
    data=load("t","data");past=load("d","menus")
    added=pack([dict(np.load((dep("add5")if i==5 else verify(DIR/"kvpaired"/("add"+str(i))))/"zero.npz"))for i in range(C_N)])
    y=data["y"];active=data["active"]
    assert y.shape==(C_N,2,2,len(ARMS),41)
    rows=[];controls=[];oracle=[];diagnosis=[]
    per={}
    for j,name in enumerate(ARMS):
        x=y[:,:,:,j]
        props=joint_contact(x[...,:40],y[:,:,:,I("new_stay"),:40])
        v=np.column_stack([x[...,b].mean((1,2))for b in (40,0,1,3,4)]+[props["joint"].all(2).mean(1),props["burden"].any(2).mean(1)])
        per[name]=v[None]
        rows.append(dict(method=name,n=C_N,issued=int(active[:,:,:,j].all((1,2)).sum()),
                     instant_N=v[:,0].mean(),full_N=v[:,1].mean(),slide_N=v[:,2].mean(),xy_mm=v[:,3].mean(),peak_N=v[:,4].mean()))
    for a,b in CONTRASTS:
        x=y[:,:,:,I(a),:40];z=y[:,:,:,I(b),:40]
        flags=joint_contact(x,z)
        passes=flags["joint"].all(2)
        counts={k:int(u.any(2).sum())if k in ("burden","over5")else int(u.all(2).sum())for k,u in flags.items()}
        controls.append(dict(method=a,reference=b,n=C_N,futures=2*C_N,
              changed=int((abs(x-z).max(-1)>DRY).all(2).sum()),**counts,repeat=int(passes.all(1).sum()),
              large=int((passes&((x-z)[...,1]<-.01).all(2)).sum())))
    for j,prefix in enumerate(PREFIX):
        correct=past["h"][:,j]==(np.arange(C_N)//12%3)[:,None]
        tag=lambda a:I(prefix+"_"+a)
        opts=y[:,:,:,tag("slot1"):tag("slot3")+1,:40]
        base=y[:,:,:,tag("stay"):tag("stay")+1,:40]
        flags=joint_contact(opts,base)
        for k in ("force","task","joint"):
            zero=joint_contact(added["y"][:,:,:,j],base)[k].all(2)
            for title in ("physical","late","strict","no_class","no_new"):
                masked=title in ("no_class","no_new")
                feasible=zero if masked else flags[k].all(2)
                actual=joint_contact(y[:,:,:,tag(title),:40],base[...,0,:])[k].all(2)
                active0=active[:,:,:,tag(title)].all(2)
                exists=feasible.any(-1)
                assert not np.any(actual&~exists)
                oracle.append(dict(history=prefix,menu="zero"if masked else"identified",criterion=k,rule=title,conditions=2*C_N,feasible=int(exists.sum()),
                      selected=int(actual.sum()),miss=int((~actual&exists).sum()),false_admit=int((active0&~actual).sum()),
                      robust=int(feasible.all(1).any(-1).sum())))
        for mode in ("no_class","no_new","early","physical","strict"):
            ix=CHOICES.index
            moves=past["moves"][:,j]
            ch=(abs(moves[:,:,ix("late")]-moves[:,:,ix(mode)]).max((-1,-2))>1.e-10)
            diagnosis.append(dict(history=prefix,other=mode,n=C_N,correct=int(correct.all(1).sum()),changed=int(ch.all(1).sum())))
    tbl=report(per,ARMS,("instant_N","full_N","slide_N","xy_mm","peak_N","joint_vs_new_stay","burden_vs_new_stay"),
               CONTRASTS,{"all":np.arange(C_N)})
    for k,r in (("scores",rows),("controls",controls),("menu",oracle),("routing",diagnosis),("pairs",tbl["pairs"])):export(out/(k+".csv"),r)
    result(dict(seed=ROOT_CAUSE,n=C_N,methods=len(ARMS),logical=int(np.prod(y.shape[:-1])),
           actual=int(data["calls"].sum()),extra_calls=int(added["calls"].sum()),extra_checks=int(added["checks"].sum()),prefix_checks=int(data["checks"].sum()),tests=len(tbl["pairs"])))


def plan():
    status=summary(DIR/"kvpaired")
    assert status["state"]=="failed"and status["failed"]==["add5"]and status["done"]==71
    extra_sources=tuple(DIR/"kvpaired"/f"add{i}"/"done.json"for i in range(72)if i!=5)
    old=tuple(ORIG/(k+str(i))/"done.json"for k in ("d","t")for i in range(0,C_N,2))
    files=LIVE_FILES+("mx_kvcauses.py","mx_kvpaired.py",DIR/"kvpaired/state.json",ORIG/"state.json")+extra_sources+old
    return dict(add5=Task("mx_kvpairfix.py",("add5",),files=files),
                summary=Task("mx_kvpairfix.py",("summary",),("add5",)))
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close(out)
    else:
        d=extra(5,load_control(("fuse",)),bundles())
        save(out/"zero.npz",**d)
        result(dict(i=5,calls=d["calls"],checks=d["checks"],strict_density_switch=True))
