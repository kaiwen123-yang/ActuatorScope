"""Selected repeat study of every early large case, including every method, after all prior 12-cell outcomes were frozen."""
from mx_wgtrial import (DIR,SOURCES,Task,dep,verify,result,play,episode,wrap,NAMES,EARLY,GRID,tag,sw_sample,load_control,
    weigh,export,Path,sys,os,np,json,joint_contact)
from mx_qxscore import scorevals
LONG=((4250032,2),(4250032,46),(4250032,54))
KEEP=("hold","five","small","physics","single","equal","seven","hold_read","hold_risk","short","wide","active_read","active_risk")
INPUT=SOURCES+("mx_wgrepeat.py","mx_wgfinal.py",DIR/"wgfinal/final/done.json")
def task(r,i,k):return tag(r,i)+"t"+str(k)
def nodes():return [(r,i,k)for r,i in LONG for k in range(2,66,8)]
def execute(r,i,k,out):
    c=tag(r,i);path=verify(DIR/"wgtrial"/c)
    d=np.load(path/"ready.npz");orig=np.load(verify(DIR/"wgtrial"/("v"+c))/"actual.npz")["y"]
    s=sw_sample(r,i);m=load_control(["fuse"]);ws=weigh()
    keys=set(KEEP)
    ok=scorevals(orig[None],orig[None,:,:,:1])["large"][0]
    keys.update(np.array(NAMES)[ok].tolist())
    assert ok.any()
    modes=[t for t in NAMES if t in keys]
    ids=[NAMES.index(t)for t in modes]
    ys=[];calls=0;repeat=0;gap=0.
    for a in ([0,1]if k==2 else [])+list(range(k,k+8)):
        block=[]
        for h,w in enumerate(ws):
            for sub in (2,4):
                memo={};row=[]
                for t in ids:
                    u=d["u"][h,t];z=d["z"][h,t];key=u.tobytes(),z.tobytes()
                    if key not in memo:
                        y,cmd=play(s,m,w[0],r,i,u,z,sub,a)
                        if not memo:common=cmd[:18]
                        np.testing.assert_array_equal(common,cmd[:18])
                        memo[key]=y
                        if a>=2:calls+=1
                        else:repeat+=1
                    row.append(memo[key])
                block.append(row)
        if a<2:
            old=orig[:,:,ids].reshape(3,2,2,len(ids),40)[:,a].reshape(6,len(ids),40)
            gap=max(gap,float(abs(old-np.array(block)).max()))
        else:ys.append(block)
    assert gap<1.e-8
    np.savez(out/"grid.npz",y=ys,methods=modes)
    result(dict(r=r,i=i,k=k,calls=calls,checks=repeat,gap=gap))
def report(out):
    allcases={};statistics=[]
    for r,i in GRID:
        path=verify(DIR/"wgtrial"/("v"+tag(r,i)))
        a=np.load(path/"actual.npz")["y"]
        v=scorevals(a[None],a[None,:,:,:1])
        if v["large"].any():allcases[r,i]=v["large"][0]
        statistics.append([v["slide_N"][0,j]for j in range(len(NAMES))])
    assert set(allcases)==set(LONG)
    rows=[];stats=[];traces=[]
    for r,i in LONG:
        blocks=[];labels=[]
        for k in range(2,66,8):
            path=dep(task(r,i,k));q=np.load(path/"grid.npz")
            traces.append(json.loads((path/"result.json").read_text()))
            if not labels:labels=q["methods"].tolist()
            assert labels==q["methods"].tolist()
            blocks.append(q["y"])
        y=np.concatenate(blocks)
        assert y.shape==(64,6,len(labels),40)
        s=joint_contact(y,y[:,:,:1])
        gain=y[:,:,:1,1]-y[...,1]
        for j,name in enumerate(labels):
            rows.append(dict(root=r,parent=i,method=name,n=len(y),original=int(allcases[r,i][NAMES.index(name)]),
               task=s["task"][:,:,j].all(1).sum(),joint=s["joint"][:,:,j].all(1).sum(),
               large=(s["joint"][:,:,j]&(gain[:,:,j]>.01)).all(1).sum(),
               over5=s["over5"][:,:,j].any(1).sum(),mean_N=gain[:,:,j].mean(),minimum_N=gain[:,:,j].min()))
    z=np.array(statistics)
    for j,k in enumerate(NAMES):
        a=z[:,j];i=int(np.argmax(abs(a)));r,num=GRID[i]
        stats.append(dict(method=k,n=len(a),average_N=a.mean(),median_N=np.median(a),
           root=r,parent=num,individual_N=a[i],leave_one_N=np.delete(a,i).mean(),improves=int((a>1.e-7).sum())))
    export(out/"repeat.csv",rows);export(out/"influence.csv",stats)
    result(dict(selected=len(LONG),roots=1,draws=64,calls=sum(v["calls"]for v in traces),
         checks=sum(v["checks"]for v in traces),gap=max(v["gap"]for v in traces)))
def plan():
    q={}
    for r,i,k in nodes():
        f=INPUT+tuple(DIR/"wgtrial"/(p+tag(r,i))/"done.json"for p in ("","v"))
        q[task(r,i,k)]=Task("mx_wgrepeat.py",(r,i,k),files=f)
    q["summary"]=Task("mx_wgrepeat.py",("summary",),tuple(q),
        files=tuple(DIR/"wgtrial"/("v"+tag(r,i))/"done.json"for r,i in GRID))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":report(out)
    else:execute(*map(int,sys.argv[1:]),out)
