"""Test a potential risk forecast against a fixed continuation, then an actual changed configuration.

The normalization is an internal property of the synthetic simulator, never a device rating.
"""
from dx_tether import *
PULLFILES=TETHER_FILES+("dx_pullrisk.py",)
LIVE_DRIVES=("nominal","physical","neural")
DECISIONS=("fixed","geometry","geometry_if","nominal","physical","neural","consensus","risk_exit")
RISK_COLS=("load","request","saturated","alarm","onset","full","point_mm","lateral_mm","moved_mm",
  "tension","force_rms","sustained","early_speed","release","recoil_mm","clip","latched","out_of_range","error_end_mm")
def estimate_stiffness(d):
    h=d["policy"]
    pos=np.array([h.geo.terms(y[:6])[-1]for y in d["history"]])
    t=np.arange(len(pos))*50
    s=d["ref"][t]/700.+(h.center-pos)@h.axis
    speed=np.diff(s,prepend=s[0])/.05
    read=d["force"]
    mask=(s>.002)&(t>=400)
    guess=700.
    if mask.any():
        w=s[mask]
        guess=np.clip((w@(read[mask]-10.*speed[mask])+700.*.00005)/(w@w+.00005),400.,1050.)
    return float(guess)

def descriptions(d,W):
    x=d["d"];geo=d["policy"].geo;co=compile_geo(x)
    fi=encode(x,d["bank"])
    z,k=decide(fi,"paired",W)
    nom=np.zeros(67)
    nom[0]=np.clip((x["m0"]-.39)/.21,-1.,1.)
    return ((nom,-1),(d["theta"],d["mode"]),(z,k))

def forecasting(d,z,j,k0,poses,paths):
    h=d["policy"];g=h.geo
    if j<0:obj=Device(g.q0,np.zeros((2,6)),.39+.21*z[0])
    else:obj=ResponseArm(g.q0,z,j,True)
    # Four-second episode forecast starts only from submitted input packets.
    obj.step(np.repeat(d["base"],50,0),env_for(0,len(d["base"])*50))
    env=tether_env(d["ref"],h.axis,h.center,g,k0,10.,"normal")
    obj.step(np.repeat(d["issued"],50,0),env[:ACH+50])
    h.restore(d["state"])
    # Nine further reference times before the first allowed pose change.
    for stamp in range(ACH+50,EARLIEST,50):
        cmd,_,_=h.step(obj.x[OBS],stamp,h.q)
        obj.step(cmd,env[stamp:stamp+50])
    start=obj.state();policy=h.snapshot()
    cells=[]
    for q,path in zip(poses,paths):
        y,u,notes=continue_pull(d,obj,start,policy,env,q,None,path)
        normal=pull_metrics(d,y,notes)
        # Only the late portion differs. No policy sees the release label.
        h.restore(policy);obj.restore(start)
        snap=tether_env(d["ref"],h.axis,h.center,g,k0,10.,"drop")
        a,w,b=continue_pull(d,obj,start,policy,snap,q,None,path)
        drop=pull_metrics(d,a,b)
        np.testing.assert_array_equal(y[:BREAK-EARLIEST],a[:BREAK-EARLIEST])
        cells.append([normal,drop])
    h.restore(d["state"])
    return cells

def pair_data(data):
    return {k:np.array([[w[k]for w in row]for row in data])for k in (*RISK_COLS,"prepeak","effort","bottleneck")}

def choose_pose(ensemble,demand,exit_weight=False):
    y={k:np.stack([m[k]for m in ensemble])for k in RISK_COLS}
    pressure=y["load"][:,:,0];tension=y["tension"][:,:,0]
    point=y["point_mm"][:,:,0];warn=(pressure[:,0]>=LEVEL).any()
    if not warn:return 0
    keep=((tension>=tension[:,:1]-.20)&(point<=np.maximum(5.,point[:,:1]+1.0))&
          (y["out_of_range"].max(2)==0)).all(0)
    if exit_weight:
        keep&=(y["early_speed"]<=y["early_speed"][:,:1]+.10).all((0,2))
    keep[0]=True
    score=pressure+.12*y["request"][:,:,0]+.00030*y["saturated"][:,:,0]
    score+=1.2*np.maximum(0.,.95-tension/demand)+.006*point
    if exit_weight:score+=.06*y["early_speed"].max(2)
    worstgain=np.min(score[:,:1]-score,0)
    choice=np.argmax(np.where(keep,worstgain,0.))
    return int(choice)if worstgain[choice]>.005 else 0

def choose_all(d,W):
    h=d["policy"]
    poses=family_poses(h)
    paths=[run_path(h,q1)for q1 in poses]
    low,high=h.geo.model.jnt_range.T
    for q,terms in paths:
        assert np.all(q>=low)and np.all(q<=high)
        assert max(abs(np.stack([u[2]for u in terms])-h.center).max(1))<1.e-4
    k0=estimate_stiffness(d)
    geom=equilibrium(h,poses)
    models=[]
    for z,j in descriptions(d,W):
        models.append(pair_data(forecasting(d,z,j,k0,poses,paths)))
    fixed=0;stat=int(np.argmin(geom))
    candidates=[fixed,stat,stat if geom[0]>=LEVEL else 0]
    candidates.extend(choose_pose([m],d["demand"])for m in models)
    candidates.extend(choose_pose(models[1:],d["demand"],q)for q in (False,True))
    selected=np.array(candidates)
    return dict(poses=poses,static=geom,chosen=selected,k_est=k0,**{k:np.stack([q[k]for q in models])for k in models[0]})

def fixed_receipt(d,t):
    # Quantify hidden pre-existing warnings without passing these facts to any planner.
    past=t["history"]
    values=past[:,59:65]/(plant.CAP/plant.KT)
    return np.r_[values[:ACH].max(),values[ACH:].max(),past[ACH,50],past[-1,50],
                  np.mean((past[:ACH+1:50,50]-d["force"])**2)**.5]

def enact(d,t,positions,sub):
    h=d["policy"];o=t["actual"];o.sub=sub
    rows=[]
    for x in positions:
        path=run_path(h,x)
        trials=[]
        for name in SHOCK_NAMES:
            e=t["env"].copy()
            if name=="drop":e[BREAK:,3:5]=0.
            y,u,notes=continue_pull(d,o,t["initial"],t["policy"],e,x,t["noise"],path)
            if name=="normal":check=y[:BREAK-EARLIEST]
            else:np.testing.assert_array_equal(check,y[:BREAK-EARLIEST])
            trials.append(pull_metrics(d,y,notes))
        rows.append(trials)
    return pair_data(rows)
