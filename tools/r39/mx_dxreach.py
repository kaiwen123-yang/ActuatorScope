"""Pre-motion static descent vs realized joint loads. Is orientation redundancy enough?"""
from dx_reach import *
R_SEED=4018711
R_N=192
R_BLOCK=4
OPTIONS_R=((False,0.,"early",False),)+tuple((fix,amp,style,other)for fix in (False,True)for amp,style,other in
 ((.004,"early",False),(.012,"early",False),(.040,"early",False),(.090,"early",False),(.040,"early",True),(.040,"late",False)))
NAMES_R=("base",)+tuple(("fixed"if h else "free")+("_reverse"if rev else "_late"if st=="late"else "_early")+str(round(1.e3*r))
                 for h,r,st,rev in OPTIONS_R[1:])
def run_reach(first,out):
    entries=[];views=[]
    for i in range(first,first+R_BLOCK):
        tr=trial(R_SEED,i,C_DRIVER[i%4],C_MATERIALS[(i//4)%3])
        z,j=calibrate(tr)
        curve=PosturePath(tr,z)
        rows=[];desc=[]
        for n,(fix,amt,mode,reversed0)in enumerate(OPTIONS_R):
            if n:ref,m=curve.path(fix,amt,mode,reversed0)
            else:ref=tr["ref"];m=np.zeros(12);m[4]=1.
            truth=dict(tr,ref=ref)
            y=[]
            for sub in (2,4):
                v,r=integrate_servo(truth,z,j,{},"static",WEIGHTS_R,sub,True)
                assert np.max(abs(np.diff(r[4],axis=0)))<=.02500001
                q=r[0][:,12:18];bounds=tr["geo"].model.jnt_range
                invalid=int(np.any((q<bounds[:,0])|(q>bounds[:,1])))
                y.append(np.r_[v,invalid,r[0][:,53].max()])
            rows.append(y);desc.append(m)
        entries.append(rows);views.append(desc)
        plant.robot.cache_clear()
        print(i,flush=True)
    a=np.array(entries).transpose(0,2,1,3)
    save(out/"sample.npz",value=a,extra=np.array(views))
    result(dict(first=first,n=R_BLOCK,trials=int(np.prod(a.shape[:-1]))))

def report_reach(out):
    dat=[dict(np.load(dep(f"p{i}")/"sample.npz"))for i in range(0,R_N,R_BLOCK)]
    v=np.concatenate([d["value"]for d in dat]);m=np.concatenate([d["extra"]for d in dat])
    assert v.shape==(R_N,2,len(NAMES_R),42)and m.shape==(R_N,len(NAMES_R),12)
    assert np.isfinite(v).all()and np.isfinite(m).all()
    b=v[:,:,0,:40]
    rows=[];tests=[];axes=[]
    any_pass=joint_contact(v[:,:,:,:40],b[:,:,None])["joint"].all(1)
    for j,k in enumerate(NAMES_R):
        idx=m[:,j]
        act=v[:,:,j,:40]
        passed=joint_contact(act,b)
        nominal=(idx[:,7:]<-1.e-8).all(1)&(idx[:,4]==1)
        for tag,f in (("all",np.ones(R_N,bool)),("descent",idx[:,0]>1.e-7),("none",idx[:,0]<=1.e-7)):
            if not f.any():continue
            q=act[f]
            ok={a:int((y[f].any(1)if a in ("burden","over5")else y[f].all(1)).sum())for a,y in passed.items()}
            torque=(q[:,:,22:28]<=b[f,:,22:28]+DRY).all(1)
            current=(q[:,:,16:22]<=b[f,:,16:22]+DRY).all(1)
            rows.append(dict(method=k,group=tag,n=len(q),planned=int(idx[f,4].sum()),static_five=int(nominal[f].sum()),
                  rms_torque5=int(torque[:,1:].all(1).sum()),rms_torque6=int(torque.all(1).sum()),
                  rms_current6=int(current.all(1).sum()),max_ik_m=idx[f,3].max(),max_edit_rad=idx[f,5].max(),
                  force_N=q[...,0].mean(),slide_N=q[...,1].mean(),xy_mm=q[...,3].mean(),peak_N=q[...,4].mean(),
                  **ok,any_limit=int(v[f,:,j,40].any(1).sum()),angle_rad=v[f,:,j,41].max()))
        for l in range(6):
            diff=act-b
            axes.append(dict(method=k,axis=l+1,n=len(act),static_delta=idx[:,6+l].mean(),
                   delta_Nm=diff[:,:,22+l].mean(),delta_A=diff[:,:,16+l].mean(),
                   peak_Nm=diff[:,:,34+l].mean(),peak_A=diff[:,:,28+l].mean(),
                   increased=int((diff[:,:,np.arange(16+l,40,6)]>DRY).any((1,2)).sum())))
        if j:
            for q in (0,1,3,4,16,22):
                value=NAMES_C[q]if q<16 else ("J1_Arms"if q==16 else "J1_Trms")
                tests.append((dict(method=k,metric=value),diff[:,:,q].mean(1)))
    pairs=[]
    for meta,d in tests:
        r=student.ppf(1.-.025/len(tests),len(d)-1)*d.std(ddof=1)/np.sqrt(len(d))
        pairs.append(dict(**meta,n=len(d),delta=d.mean(),lo=d.mean()-r,hi=d.mean()+r,lower=int((d<0.).sum())))
    export(out/"actual.csv",rows);export(out/"axes.csv",axes);export(out/"pairs.csv",pairs)
    result(dict(seed=R_SEED,n=R_N,names=NAMES_R,choices=OPTIONS_R,tests=int(np.prod(v.shape[:-1])),
          strict_possible=int(any_pass.any(1).sum()),all_five=int((m[:,1:,1]==5).all(1).sum()),
          max_error=float(m[:,:,3].max()),comparisons=len(tests)))

def plan():
    verify_graph("dxgeocert",True)
    jobs={f"p{i}":Task("mx_dxreach.py",(i,),files=REACHFILES)for i in range(0,R_N,R_BLOCK)}
    jobs["summary"]=Task("mx_dxreach.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    arg=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if arg=="summary":report_reach(out)
    else:run_reach(int(arg),out)
