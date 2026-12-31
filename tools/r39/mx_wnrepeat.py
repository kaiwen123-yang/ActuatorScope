"""Fresh shared feedback draws on the same nine historical triggers; never additional independent systems."""
from mx_wncase import (IDS,NAMES,play_all,WIN,DIR,verify,Task,dep,result,export,tag,joint_contact,
                       np,Path,sys,os,json)
F=WIN+("mx_wncase.py","mx_wnrepeat.py",DIR/"wncase/summary/done.json")
TESTS=("hold","late_risk","early_alone","primary","task","updated","maximum","triple","median","fifth_only")
def case(r,i,d):return tag(r,i)+"_"+str(d)
def rounds(r,i):return tuple(range(2,66 if i==44 else 34,8))
def draw(r,i,b,out):
    w=dict(np.load(verify(DIR/"wncase"/tag(r,i))/"actions.npz"))
    v,c=play_all(r,i,w,range(b,b+8),TESTS)
    np.savez(out/"outcomes.npz",y=v)
    result(dict(root=r,parent=i,first=b,calls=c))
def close(out):
    records=[];totals=[];joint=[];traces=[]
    for r,i in IDS:
        series=[]
        for d in rounds(r,i):
            p=dep(case(r,i,d));series.append(np.load(p/"outcomes.npz")["y"])
            traces.append(json.loads((p/"result.json").read_text()))
        y=np.concatenate(series);b=y[:,:,:1]
        a=joint_contact(y,b);g=b[...,1]-y[...,1]
        for n,key in enumerate(TESTS):
            v=a["joint"][:,:,n].all(1)
            large=(a["joint"][:,:,n]&(g[:,:,n]>.01)).all(1)
            delta=y[:,:,n,16:]-y[:,:,0,16:]
            E=delta[:,:,4]*1000.
            records.append(dict(root=r,parent=i,method=key,n=len(y),task=a["task"][:,:,n].all(1).sum(),
                joint=v.sum(),large=large.sum(),high=a["over5"][:,:,n].any(1).sum(),
                full_gain=(b[:,:,0,0]-y[:,:,n,0]).mean(),mean_N=g[:,:,n].mean(),minimum_N=g[:,:,n].min(),
                fifth_mA=E.mean(),maximum_fifth_mA=E.max(),fifth_fail=(E>1.e-4).any(1).sum(),
                other_fail=(np.delete(delta,4,-1)>1.e-7).any((1,2)).sum()))
        joint.append(y[:32])
    t=np.stack(joint);d=t[:,:,:,:1];j=joint_contact(t,d)
    for ix,key in enumerate(TESTS):
        v=j["joint"][:,:,:,ix].all(-1);ref=j["joint"][:,:,:,TESTS.index("primary")].all(-1)
        g=d[:,:,:,0,1]-t[:,:,:,ix,1]
        totals.append(dict(method=key,n=len(t),draws=32,events=len(t)*32,complete=v.sum(),
          gained=(v&~ref).sum(),lost=(~v&ref).sum(),large=(v&(g.min(-1)>.01)).sum(),
          large32=(v&(g.min(-1)>.01)).all(1).sum(),full32=v.all(1).sum(),
          high=j["over5"][:,:,:,ix].any(-1).sum(),mean_N=g.mean()))
    export(out/"cases.csv",records);export(out/"summary.csv",totals)
    result(dict(n=len(t),draws=sum(8*len(rounds(r,i))for r,i in IDS),calls=sum(v["calls"]for v in traces),
               methods=len(TESTS),logical=6*len(TESTS)*8*len(traces)))
def plan():
    jobs={}
    for r,i in IDS:
        f=F+(DIR/"wncase"/tag(r,i)/"done.json",)
        for j in rounds(r,i):jobs[case(r,i,j)]=Task("mx_wnrepeat.py",(r,i,j),files=f)
    jobs["summary"]=Task("mx_wnrepeat.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":close(out)
    else:draw(*map(int,sys.argv[1:]),out)
