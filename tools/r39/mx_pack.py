"""Build legal-observation and separate label arrays for causal arm forecasts."""
from mx_linear import *
from mx_roll import TASKS,grid,parent
from mx_flow import verify,result,dep
import json
import csv

FIT_SEED=3991212
QUERY_SEED=3991211
MAXLEN=76
HISTORY=10
STEPS=4
# Fixed query positions, common within tasks and chosen by the nominal task schedule.
CUTS=dict(pad=(12,18,24,33,44,47,48,49,50,51,52,54,56,60,65,70),
          brake=(10,11,13,15,17,19,21,23,26,28,30,32,34,36,40,43),
          lift=(10,14,20,25,30,34,40,44,48,50,52,54,55,57,61,66),
          pull=(10,14,19,21,25,30,34,38,42,46,50,52,54,55,59,65))
assert all(min(a)>=HISTORY and max(a)+STEPS<n for a,n in
           zip([CUTS[k] for k in TASKS],(76,48,72,74)))

def axis(task,sign):
    if task!="pull":return Z
    e=np.array([.78,sign*.26,.57])
    return e/np.linalg.norm(e)

def trainmeta(i):
    # Mirror only the generator's random draw schedule to reconstruct teacher payload tags.
    q,d,s=parent(FIT_SEED,i)
    rng=np.random.default_rng([FIT_SEED,i,51])
    data={}
    for task in TASKS:
        rows=[]
        for j in range(6):
            options=list(grid(task))
            mass,case,k,_=options[rng.integers(0,len(options))]
            if task!="pull":mass=rng.uniform(.12,.66)
            if task in ("pad","lift","pull"):k*=rng.uniform(.87,1.13)
            rate=rng.uniform(.2,.95)
            rows.append((mass,axis(task,s if j<3 else -s),k,case,rate))
        data[task]=rows
    return data

def readings(data,task,ids):
    return {k:data[task+k][ids].astype(float) for k in
            ("q","u","i","vel","tau","ext","f","peak","force_peak")}

def pack_arrays(task,g,obs,axisvec,masses):
    # Condition only on legal q0, task class, axis and observed inputs.
    q,u,amp=[obs[k] for k in ("q","u","i")]
    np.testing.assert_allclose(q[:,0],np.tile(g.q0,(len(q),1)),atol=1.e-6)
    sys=assemble(g);matrix,L=state_matrices(sys,axisvec)
    x,r=filter_history(q-g.q0,amp,u-g.q0,g.g0,matrix,L)
    visible=np.concatenate([q-g.q0,amp-g.g0/plant.KT,u-g.q0,x,r],2)
    # Everything after this point is a teacher or audit field, never an encoder feature.
    net=obs["ext"]@axisvec
    orth=np.zeros_like(net)
    if task=="brake":
        for j,mass in enumerate(masses):
            net[j],orth[j]=axial_weight(q[j],obs["vel"][j],obs["tau"][j],mass)
    contact=obs["f"][:,:,0]  # lift: support; pad: pressure; pull: tension; brake: undefined (masked)
    label=np.concatenate([q-g.q0,amp-g.g0/plant.KT,obs["tau"]-g.g0,obs["vel"],
                          net[:,:,None],contact[:,:,None],obs["peak"],obs["force_peak"][:,:,None]],2)
    kind=np.eye(4)[TASKS.index(task)]
    config=np.r_[g.q0,g.g0,axisvec,kind,sys[-1].ravel()]
    a=dict(vis=visible,lab=label,mat=matrix[None],config=config[None],gain=L[None],orth=orth)
    assert all(np.isfinite(v).all() for v in a.values())
    return a

def combine(blocks):
    data={};ids=[];pids=[];indices=[];lengths=[]
    for i,(parent_id,loc,block) in enumerate(blocks):
        batch,length=block["vis"].shape[:2]
        for k,v in block.items():
            if k in ("vis","lab","orth"):
                v=np.pad(v,[(0,0),(0,MAXLEN-length)]+[(0,0)]*(v.ndim-2),mode="edge")
            data.setdefault(k,[]).append(v)
        pids.extend([parent_id]*batch);ids.extend([i]*batch);indices.extend(loc);lengths.extend([length]*batch)
    return dict(**{k:np.concatenate(v).astype(np.float32) for k,v in data.items()},
        idx=np.array(ids),parent=np.array(pids),index=np.array(indices),length=np.array(lengths))

def run(mode,start,stop,out):
    blocks=[]
    for i in range(start,stop):
        if mode=="fit":
            root=verify(DIR/"wave"/f"train_{i//8:02}",False)
            meta=trainmeta(i)
            g=Geometry(parent(FIT_SEED,i)[0])
            with np.load(root/f"train{i}.npz") as d:
                for task in TASKS:
                    for loc in ([np.arange(3),np.arange(3,6)] if task=="pull" else [np.arange(6)]):
                        obs=readings(d,task+"_",loc)
                        m=[meta[task][j][0] for j in loc]
                        axisvec=meta[task][loc[0]][1]
                        blocks.append((i,loc,pack_arrays(task,g,obs,axisvec,m)))
        elif mode=="study":
            q,_,s=parent(QUERY_SEED,i)
            g=Geometry(q)
            for task in TASKS:
                if i>=32 and task=="pad":continue
                root=verify(DIR/"wave"/f"{task}_{i//2:02}",False)
                with (root/f"p{i}.csv").open() as f:
                    rows=[r for r in csv.DictReader(f) if r["mode"]=="joint" and r["policy"]!="calibrated"]
                loc=[int(r["index"]) for r in rows]
                masses=[float(r["mass"]) for r in rows]
                with np.load(root/f"p{i}.npz") as d:obs=readings(d,"",loc)
                blocks.append((i,loc,pack_arrays(task,g,obs,axis(task,s),masses)))
        else:raise ValueError(mode)
    arrays=combine(blocks)
    save(out/"arrays.npz",**arrays)
    result(dict(mode=mode,start=start,stop=stop,roots=len(blocks),trajectories=len(arrays["idx"]),
       max_orthogonal_Nm=float(arrays["orth"].max()),length=int(arrays["length"].sum())))

def check():
    # Challenge history dependence; CPU-only regression does not select any model.
    err=audit()
    for i in (0,71,255,511):
        g=Geometry(parent(FIT_SEED,i)[0])
        meta=trainmeta(i)
        from mx_policy import GROUPS,controller
        fn=verify(DIR/"wave"/f"train_{i//8:02}",False)/f"train{i}.npz"
        for t in TASKS:
            for j in (0,5):
                m,a,k,c,rate=meta[t][j]
                tr=schedule(t,g.q0,parent(FIT_SEED,i)[1],m,c,k,
                            np.sign(a[1]) if t=="pull" else (-1.)**(i+(j>=3)))
                methods=[v for v in GROUPS[t] if v not in ("preview","calibrated")]
                data=record(tr,controller(tr,methods[j%len(methods)],False,rate=rate))
                with np.load(fn) as ar:
                    for key in ("q","i","tau","u","ext"):
                        np.testing.assert_array_equal(data[key].astype("f"),ar[t+"_"+key][j])
                old={k:v[None] for k,v in data.items()}
                v=pack_arrays(t,g,old,a,[m])
                # Perturb all teacher fields and future signals.
                for k,x in old.items():
                    if x.dtype==np.float64:
                        if k not in ("q","u","i"):x+=.01
                        else:x[:,20:]+=.002
                w=pack_arrays(t,g,old,a,[m])
                for k in ("config","mat","gain"):np.testing.assert_array_equal(v[k],w[k])
                np.testing.assert_array_equal(v["vis"][:,:20],w["vis"][:,:20])
    result(dict(poses=24,linear_error_rad=err,replay=32,causality=32))

if __name__=="__main__":
    if sys.argv[1]=="check":check()
    elif sys.argv[1]=="summary":
        rows=[json.loads((dep(k)/"result.json").read_text()) for k in json.loads(os.environ["MX_DEPS"])]
        result({mode:dict(trajectories=sum(x["trajectories"] for x in rows if x["mode"]==mode),
                observations=sum(x["length"] for x in rows if x["mode"]==mode)) for mode in ("fit","study")})
    else:run(sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),Path(os.environ["MX_OUT"]))
