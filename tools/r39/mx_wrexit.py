"""Release-window ablation on the nine historical WM cases. No outcome optimization in the generator."""
from mx_wncase import (IDS,OPTIONS,source,tag,load_control,weigh,sw_sample,play,DIR,verify,
            np,json,os,sys,Path,Task,dep,export,result,joint_contact,F)
from mx_worecourse import R,I
WINDOW=46
START=WINDOW-25
EARLY=WINDOW-15
KEYS=("original","cut","half","opposite_half","reverse","cut_early","cut_late","fade",
      "fifth_cut","fifth_half_reverse","fifth_reverse","except_fifth","remove_tangent","remove_null",
      "no_exit_after54","invert_after54")
from of_policy import basis as pose
from mx_core import Geometry
from mx_wgstart import prefix
EX=F+("mx_worecourse.py","mx_wrexit.py","mx_wgstart.py","of_policy.py",DIR/"worecourse/summary/done.json")
def switches(u,z,geo,qr):
    assert u.shape==(49,6)and z.shape==(39,6)
    W=u[10:]+z
    N,T,_=pose(geo,qr,np.ones(6))
    change=np.einsum("tij,tj->ti",N,W)
    sel=np.zeros(6);sel[4]=1.
    P=np.clip((np.arange(39)-20.)/8.,0.,1.)[:,None]
    q=np.where(np.arange(39)[:,None]<29.,0.,W)
    edits=np.stack([0.*W,W,.5*W,1.5*W,2.*W,u[10:],z,P*W,
              W*sel,1.5*W*sel,2.*W*sel,W*(1.-sel),W-change,change,q,2.*q])
    edits[:,:START]=0.
    out=z-edits
    ok=(abs(out).max((1,2))<=.005001)&(abs(out+u[None,10:]).max((1,2))<=.005001)
    out[~ok]=z
    assert np.array_equal(out[:,:START],np.broadcast_to(z[:START],out[:,:START].shape))
    return out,ok
def capture(r,i,out):
    d=source(r,i);k=OPTIONS.index("primary");s=sw_sample(r,i);m=load_control(["fuse"])
    v=[];a=[];ref=d["z"][:,k];u=d["u"][:,k]
    for h,w in enumerate(weigh()):
        agent,_=prefix(s,r,i,m,w[0])
        z,ok=switches(u[h],ref[h],agent.geom,agent.ref["qr"][25:])
        v.append(z);a.append(ok)
    np.savez(out/"moves.npz",u=u,z=v,valid=a)
    result(dict(root=r,parent=i,rejected=int((~np.array(a)).sum())))
def execute(r,i,out):
    d=dict(np.load(dep(tag(r,i))/"moves.npz"))
    m=load_control(["fuse"]);ws=weigh();s=sw_sample(r,i)
    reference=np.load(verify(DIR/"wmtrial"/("x"+tag(r,i)))/"scored.npz")["y"]
    base=reference[:,:,OPTIONS.index("hold")];current=reference[:,:,OPTIONS.index("primary")]
    values=[];calls=0;gap=0.;slide=0.
    for h,w in enumerate(ws):
        series=[]
        for rep in (0,1):
            for b in (2,4):
                ms={};q=[]
                for z in d["z"][h]:
                    key=z.tobytes()
                    if key not in ms:
                        y,cmd=play(s,m,w[0],r,i,d["u"][h],z,b,rep);calls+=1
                        if not ms:first=cmd[:WINDOW]
                        np.testing.assert_array_equal(cmd[:WINDOW],first)
                        ms[key]=y
                    q.append(ms[key])
                series.append(q)
        values.append(series)
    v=np.stack(values);gap=float(abs(v[:,:,0]-current).max())
    slide=float(abs((v-current[:,:,None])[...,[1,3,6]]).max())
    assert gap<1.e-9 and slide<1.e-9
    np.savez(out/"values.npz",y=v,b=base)
    result(dict(r=r,i=i,gap=gap,slide=slide,calls=calls))
def close(out):
    details=[];summaries=[];stats=[]
    for r,i in IDS:
        folder=dep("x"+tag(r,i));a=np.load(folder/"values.npz")
        stats.append(json.loads((folder/"result.json").read_text()))
        v=a["y"];b=a["b"][:,:,None];delta=v-b
        m=joint_contact(v,b)
        for j,key in enumerate(KEYS):
            d=delta[:,:,j]
            details.append(dict(root=r,parent=i,method=key,cells=12,task=m["task"][:,:,j].sum(),joint=m["joint"][:,:,j].sum(),
                large=(m["joint"][:,:,j]&(-d[...,1]>.01)).sum(),high=m["over5"][:,:,j].sum(),
                mean_slide_N=-d[...,1].mean(),minimum_slide_N=-d[...,1].max(),fifth_mA=d[...,20].mean()*1000.,
                fifth_max_mA=d[...,20].max()*1000.,other_fail=(np.delete(d[...,16:],4,-1)>1.e-7).sum()))
    for key in KEYS:
        rows=[v for v in details if v["method"]==key]
        summaries.append(dict(method=key,n=len(rows),complete=sum(v["joint"]==12 for v in rows),
           cells=sum(v["joint"]for v in rows),tasks=sum(v["task"]for v in rows),high=sum(v["high"]>0 for v in rows)))
    export(out/"details.csv",details);export(out/"overview.csv",summaries)
    result(dict(n=len(IDS),arms=len(KEYS),max_gap=max(t["gap"]for t in stats),max_slide_change=max(t["slide"]for t in stats),
        calls=sum(t["calls"]for t in stats),rejected=sum(json.loads((dep(tag(r,i))/"result.json").read_text())["rejected"]for r,i in IDS)))
def plan():
    q={}
    for r,i in IDS:
        k=tag(r,i)
        q[k]=Task("mx_wrexit.py",("capture",r,i),files=EX+(DIR/"wmtrial"/k/"done.json",))
        q["x"+k]=Task("mx_wrexit.py",("test",r,i),(k,),files=(DIR/"wmtrial"/("x"+k)/"done.json",))
    q["summary"]=Task("mx_wrexit.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:dict(capture=capture,test=execute)[sys.argv[1]](int(sys.argv[2]),int(sys.argv[3]),out)
