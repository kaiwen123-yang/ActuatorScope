"""Early bounded geometry and approach changes. Prefix has no material label or later gain reading."""
from mx_qxarena import (name,ids,leg,execute_now,init_world,controller,sw_sample,plant,load_control,
                         weigh,Task,DIR,dep,verify,pack,save,result,FILES)
from pathlib import Path
import os,sys,numpy as np
ACTIONS=("stay","early_pose","late_pose","early_press","late_press","early_lift","late_lift",
         "early_mix","late_mix")
def schedule(geom,ref):
    # Only nominal geometry and task reference from the first measurement.
    q=ref["qr"][30];target=ref["request"][1500,3]
    def burden(v):
        _,g,_,jac,_=geom.terms(v)
        return np.linalg.norm(g-jac[2]*target)**2
    J=geom.terms(q)[3];N=np.eye(6)-np.linalg.pinv(J)@J
    e=1.e-5
    grad=np.array([(burden(q+b)-burden(q-b))/(2*e)for b in np.eye(6)*e])
    z=-N@grad;z*=.004/max(abs(z).max(),1.e-9)
    assert np.linalg.norm(J@z)<1.e-9
    xyz=np.linalg.pinv(J)@np.array([0.,0.,-.00040])
    xyz*=min(1.,.003/max(abs(xyz).max(),1.e-10))
    t=np.arange(64)+1.
    ramp=lambda s:.5-.5*np.cos(np.pi*np.clip(s,0.,1.))
    stages=[ramp((t-k)/10.)*(1.-ramp((t-38.)/10.))for k in (4,24)]
    tr=[np.zeros((64,6))]
    for v in (z,xyz,-xyz,z+.50*xyz):
        for gate in stages:tr.append(gate[:,None]*v)
    a=np.stack(tr)
    assert not a[:,0:4].any() and not a[2::2,:24].any() and not a[:,48:].any()
    return a
def prepare(r,i):
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    a=controller(s,m,w,geometry=False);env=init_world(s,r,i,2)
    try:a.start_step(env.sensed(0),s[0]["d"]["m0"],s[3])
    finally:env.reset_parameters()
    return schedule(a.geom,a.ref)
def run(r,i,moves):
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    rows=[];zero=np.zeros((44,6))
    try:
        for w in ws:
            cases=[]
            for rep in (0,1):
                for sub in (2,4):
                    ys=[];offset=[];pre=[];commands=[]
                    for j,mv in enumerate(moves):
                        def apply(a,k):
                            if k==0:a.ctrl.pi.preview+=mv
                        d=execute_now(s,m,w[0],r,i,zero,np.zeros(2),rep,sub,advance=apply)
                        if not j:base=d["cmd"]
                        count=5 if j%2 else 25
                        np.testing.assert_array_equal(d["cmd"][:count],base[:count])
                        ys.append(d["y"]);offset.append(abs(d["cmd"]-base).max())
                        pre.append(abs(d["cmd"][:11]-base[:11]).max())
                    cases.append(dict(y=np.stack(ys),edit=np.array(offset),before=np.array(pre)))
            rows.append(pack(cases))
    finally:plant.robot.cache_clear()
    return pack(rows)
def plan():
    a={};b={}
    for r,i in ids():
        tag=name(r,i);pre="pre"+tag
        a[pre]=Task("mx_qxearly.py",("pre",r,i),files=FILES+("mx_qxarena.py",))
        b[tag]=Task("mx_qxearly.py",("eval",r,i),(pre,))
    return {**a,**b}
if __name__=="__main__":
    mode,r,i=sys.argv[1:];r=int(r);i=int(i);out=Path(os.environ["MX_OUT"])
    if mode=="pre":
        v=prepare(r,i);save(out/"tapes.npz",tapes=v);result(dict(root=r,parent=i,options=ACTIONS))
    else:
        v=np.load(dep("pre"+name(r,i))/"tapes.npz")["tapes"]
        d=run(r,i,v);assert np.isfinite(d["y"]).all();save(out/"tests.npz",**d)
        result(dict(root=r,parent=i,n=12*len(v)))
