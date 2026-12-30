"""Paired interventions on the observer, access to measurements, and pulses.
Compute menus before evaluation. Every policy supplies its own actual feedback and observations.
"""
from kv_live import *
from mx_flow import Task,result,verify_graph,dep
from kv_learn import report,groups
from base39 import export
import os,sys
from pathlib import Path

ROOT_CAUSE=4030032
C_N=72
SETTINGS=((True,False),(True,True),(False,False))
CHOICES=("stay","first","physical","early","late","strict","no_class","no_new","slot1","slot2","slot3")
PREFIX=("new","probe","old")
ARMS=tuple(p+"_"+k for p in PREFIX for k in CHOICES)+("gru_stack","local_stack")
I=lambda key:ARMS.index(key)
CONTRASTS=(("new_late","new_stay"),("new_late","new_physical"),("new_late","new_first"),
 ("new_late","new_early"),("new_late","new_no_class"),("new_late","new_no_new"),
 ("new_late","old_late"),("new_stay","old_stay"),("new_late","old_stay"),
 ("new_late","local_stack"),("new_late","gru_stack"),("new_strict","new_late"),
 ("probe_late","probe_no_class"),("probe_late","probe_no_new"),("probe_late","new_late"),
 ("probe_stay","new_stay"),("probe_late","probe_stay"),("probe_no_new","new_no_new"))
def past(s,m,w,i,updated,pulse,sub):
    a=controller(s,m,w,updated,pulse);env=init_world(s,ROOT_CAUSE,i,sub)
    commands=[]
    try:
        for k in range(25):
            y=env.sensed(k)
            if k==0:a.start_step(y,s[0]["d"]["m0"],s[3])
            if k<20:a.past_xy.append(a.geom.terms(y[:6])[4][:2].copy())
            u=a.step(k,y)[0];commands.append(u)
            if k==19 and sub==2:packet=seal(a)
            if k<24:env.advance(k,u)
    finally:env.reset_parameters()
    return np.stack(commands),a.infer(m[2]),reading(a),packet if sub==2 else None
def prepare(i,m,w):
    s=sw_sample(ROOT_CAUSE,i);data=[]
    for update,pulse in SETTINGS:
        group=[]
        for sub in (2,4):
            cmd,h,latest,packet=past(s,m,w,i,update,pulse,sub)
            if sub==2:planned=bank(packet,m[1]["fuse"],m[3])
            actions=[];selected=[]
            for name in CHOICES:
                idx=h
                if name=="stay":j=0
                elif name.startswith("slot"):j=int(name[-1])
                elif name=="no_class":
                    idx=0;j=select(planned,0,latest,w,"late")
                elif name=="no_new":
                    idx=0;j=select(planned,0,planned[3],w,"late")
                else:j=select(planned,h,latest,w,name)
                actions.append(planned[0][idx,j])
                selected.append([idx,j])
            group.append(dict(cmd=cmd,h=h,moves=np.stack(actions),keys=np.array(selected)))
        data.append(pack(group))
    plant.robot.cache_clear()
    return pack(data)
def execute(i,m,w,z):
    s=sw_sample(ROOT_CAUSE,i)
    groups=[];calls=0;checks=0
    for rep in (0,1):
        for r,sub in enumerate((2,4)):
            rows=[];active=[]
            for k,(update,pulse)in enumerate(SETTINGS):
                cache={}
                for move in z["moves"][k,r]:
                    key=move.tobytes()
                    if key not in cache:
                        q=episode(s,m,w,ROOT_CAUSE,i,rep,sub,update,pulse,forced=move)
                        np.testing.assert_array_equal(z["cmd"][k,r],q["cmd"][:25])
                        assert z["h"][k,r]==q["flags"][0]
                        if not cache:base=q
                        else:
                            np.testing.assert_array_equal(base["proof"],q["proof"]);checks+=1
                        cache[key]=(q["y"],abs(q["cmd"]-base["cmd"]).max()>1.e-10);calls+=1
                    y,used=cache[key];rows.append(y);active.append(used)
            for k in ("gru","local"):
                b=run_stream(s,m,k,"stack",ROOT_CAUSE,i,rep,sub,(np.zeros(64,bool),True))
                rows.append(b["y"]);active.append(bool(b["decision"][5]));calls+=1
            groups.append(dict(y=np.stack(rows),active=np.array(active)))
    plant.robot.cache_clear()
    data={k:v.reshape(2,2,*v.shape[1:])for k,v in pack(groups).items()}
    return dict(data,calls=calls,checks=checks)
def block(i,out,design):
    w=bundles();m=load_control(("fuse","gru","local"));buf=[]
    if not design:batch=dict(np.load(dep(f"d{i}")/"menus.npz"))
    for j in range(2):
        a=prepare(i+j,m,w)if design else execute(i+j,m,w,{k:v[j]for k,v in batch.items()})
        buf.append(a)
    data=pack(buf)
    assert all(np.isfinite(v).all()for v in data.values())
    save(out/("menus.npz"if design else"data.npz"),**data)
    result(dict(i=i,design=design,n=2))
def close(out):
    def load(k,file):
        items=[dict(np.load(dep(k+str(i))/(file+".npz")))for i in range(0,C_N,2)]
        return {p:np.concatenate([a[p]for a in items])for p in items[0]}
    data=load("t","data");past=load("d","menus")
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
            feasible=flags[k].all(2)
            for title in ("physical","late","strict","no_class","no_new"):
                actual=joint_contact(y[:,:,:,tag(title),:40],base[...,0,:])[k].all(2)
                active0=active[:,:,:,tag(title)].all(2)
                exists=feasible.any(-1)
                assert not np.any(actual&~exists)
                oracle.append(dict(history=prefix,criterion=k,rule=title,conditions=2*C_N,feasible=int(exists.sum()),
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
           actual=int(data["calls"].sum()),prefix_checks=int(data["checks"].sum()),tests=len(tbl["pairs"])))
def plan():
    for g in ("kvpeak","kvest","kvbound"):verify_graph(g,True)
    tasks={f"d{i}":Task("mx_kvcauses.py",("d",i),files=LIVE_FILES)for i in range(0,C_N,2)}
    for i in range(0,C_N,2):tasks[f"t{i}"]=Task("mx_kvcauses.py",("t",i),(f"d{i}",))
    tasks["summary"]=Task("mx_kvcauses.py",("summary",),tuple(tasks))
    return tasks
if __name__=="__main__":
    key=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if key=="summary":close(out)
    else:block(int(sys.argv[2]),out,key=="d")
