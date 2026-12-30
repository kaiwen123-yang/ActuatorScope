"""Joint pose, preview and scheduled feedback search. Every recipe uses exactly eight amplitudes."""
from of_policy import *
from mx_core import Geometry
CINPUT=CTRL_FILES_OF+("of_menu.py",)
CPARENTS=(4060031,4060032)
# name, count of shared scenarios, temporal width, slide bias, null-space weight.
RECIPES=(("full",5,3.,1.,1.65),("no_pose",5,3.,1.,1.65),("no_path",5,3.,1.,1.65),
         ("no_feedback",5,3.,1.,1.65),("local",3,3.,1.,1.65),("push",3,1.,8.,1.),
         ("balanced",3,1.,0.,1.),("fast",1,2.,4.,1.4),("wide",5,1.,5.,.85),
         ("smooth",5,5.,.0,2.),("masked",5,3.,1.,1.65))
OPTIONS=("hold","nr_smooth",*(a[0]for a in RECIPES))
DEPLOY=tuple(i for i,k in enumerate(OPTIONS)if k not in ("hold","masked","no_pose","no_path","no_feedback"))
def common(b,h):return [b[t]for t in (0,3,6,3*h+1,3*h+2)]
def chosen_set(b,h,n):
    return common(b,h)if n==5 else b[h*3:h*3+n]
def policy_trace(w,move,fb):
    q=replay(w,move,fb,True);a=q["history"];g=w["inputs"][4]
    f=np.column_stack((a[:,0]-g[:,3],(a[:,3:5]-g[:,:2])*1000.,a[:,12:24]))
    return a[:,12:24],intervals(combine(f,np.column_stack((a[:,0],abs(a[:,12:24]))),a[:,6:12])),q["y"]
def virtual_data(pkt,b,h,at,mv,fb,gain):
    base=pkt[1];tr=[];vals=[];terms=[];cross=[]
    for r in dict.fromkeys([3*h,3*h+1,3*h+2,0,3,6]):
        w=b[r]["estimate"];features=[];branches=[];cache={}
        for k,(z,f)in enumerate(zip(mv,fb)):
            key=z.tobytes()+f.tobytes()
            if key not in cache:cache[key]=policy_trace(w,z,f)
            wave,y,u=cache[key];value=extend(u,base)
            if not k:x0=wave;v0=value
            a=signature(x0,wave,base[1][1:])
            if r//3==h:features.append(a)
            if r==3*h:tr.append(y);vals.append(value)
            if not r%3:
                branches.append(np.column_stack((v0[6:18],v0[18:30],value[6:18]-v0[6:18],
                                                   value[18:30]-v0[18:30],a[:,:10])))
        if r//3==h:terms.append(features)
        if not r%3:cross.append((r,branches))
    return dict(moves=mv,feedback=fb,gain=gain,trace=np.stack(tr),values=np.stack(vals),obs=at[0],
            hidden=at[1],hyp=h,prior=base[0],past=base[1],features=np.stack(terms,1),
            counter=np.stack([v for j,v in sorted(cross)],1))
def proposals(geo,qr,pkt,b,h,h0):
    pref=pkt[1];scale=motion_scales(dict(y=b[0]["output"]))[:6];proj=basis(geo,qr,scale)
    null,task,err=proj
    prior=common(b,h);old,g=evaluate_ray(prior,pref,solve_grid(prior,pref,"smooth"))
    moves=[np.zeros((44,6)),old];fb=[np.zeros(2),np.zeros(2)];gains=[0.,g];size=[np.zeros(3)]*2
    dev=[];t=time.perf_counter()
    for key,n,width,bias,bal in RECIPES:
        ctx=chosen_set(b,h0 if key=="masked"else h,n)
        p,r,f=direction(ctx,pref,proj,scale,key,width,bias,bal)
        action,force,gap,amp=search(ctx,pref,(p,r,f))
        if gap>0.:
            a=amp[0]/max(abs(p).max(),1.e-30)
            # Evaluate the second-order Cartesian leakage of the null component alone.
            u=int(np.linalg.norm(p,axis=1).argmax())
            dev.append(np.linalg.norm(geo.terms(qr[u]+a*p[u])[4]-geo.terms(qr[u])[4]))
        moves.append(action);fb.append(force);gains.append(gap);size.append(amp)
    assert not np.stack(moves)[:,:5].any()
    return np.stack(moves),np.stack(fb),np.array(gains),np.stack(size),np.array([err,max(dev,default=0.)])
def one(s,m,w,seed,i,geo,qr):
    t=time.perf_counter()
    pkt,h0,h,at,cmd=origin(s,m,w,seed,i)
    t1=time.perf_counter()
    b=slopes(derivatives(worlds(pkt,m)));t2=time.perf_counter()
    a,f,g,size,err=proposals(geo,qr,pkt,b,h,h0);t3=time.perf_counter()
    d=virtual_data(pkt,b,h,at,a,f,g);t4=time.perf_counter()
    assert np.isfinite(g).all()
    return dict(**d,cmd=cmd,early=h0,size=size,error=err,times=np.diff([t,t1,t2,t3,t4]))
def design_c(seed,i):
    m=load_control(["fuse"]);w=weigh();s=sw_sample(seed,i);loop();all_steps()
    geo,qr=scene(s,m,w[0][0],seed,i)
    return pack([one(s,m,q[0],seed,i,geo,qr)for q in w])
