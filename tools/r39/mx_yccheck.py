"""Small causality, saturation and no-action audit without reading a control score table."""
from yc_feedback import evaluate
from mx_ycplan import *
from zk_io import episode
from zk_solve import wrap
SOURCE=Q0+("yc_feedback.py","mx_yccheck.py","dx_phase.py","jx_episode.py","zk_io.py")
CASES=tuple((POP[h][0],POP[h][1],t)for h,t in ((0,0),(1,0),(2,2),(3,3),(74,0),(75,3)))
def audit(r,i,t):
    m=load_control(["fuse"]);w=weigh()[0][0];s=sw_sample(r,i)
    d=reader(r,i,t,("raw","K","cmd"));V=read("joint",t,r,i,("M",))["M"][0].astype(float)
    M=d["raw"][0].astype(float)
    rng=np.random.default_rng([r,i,65591]);a=rng.normal(size=48);a*=.00080/abs(T@a).max()
    z=(T@a).reshape(39,6);H=V@a
    assert not z[:5].any()and not H[:6].any()
    anchor=episode(s,m,w,r,i,t,wrap(z*0.))
    direct=evaluate(s,m,w,r,i,t,2,0,z*0.,H*0.,M,record=True)
    gap=max(float(abs(direct[k]-anchor[k]).max())for k in ("y","cmd"))
    closure=0.;diff=[]
    for rep in (0,1):
        for den in (2,4):
            x=evaluate(s,m,w,r,i,t,den,rep,z,H,M,record=True)
            if den==2:np.testing.assert_array_equal(x["cmd"][:25],d["cmd"][0])
            for j in (6,20,32):
                fake=H.copy();fake[j:]+=.0002
                y=evaluate(s,m,w,r,i,t,den,rep,z,fake,M)
                closure=max(closure,float(abs(x["cmd"][:26+j]-y["cmd"][:26+j]).max()))
                diff.append(float(abs(x["cmd"]-y["cmd"]).max()))
    assert gap<1.e-12 and closure==0. and min(diff)>1.e-10,(gap,closure,min(diff))
    return dict(r=r,i=i,t=t,gap=gap,lead=closure,lag=min(diff),calls=18)
def plan():
    q={task(r,i,t):Task("mx_yccheck.py",(r,i,t),files=SOURCE+(DIR/"ycscene"/task(r,i,t)/"done.json",))for r,i,t in CASES}
    q["summary"]=Task("mx_yccheck.py",("summary",),tuple(q))
    return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(task(r,i,t))/"result.json").read_text())for r,i,t in CASES]
        export(out/"cases.csv",rows)
        result(dict(calls=sum(v["calls"]for v in rows),lead=max(v["lead"]for v in rows),
                    gap=max(v["gap"]for v in rows),lag=min(v["lag"]for v in rows)))
    else:result(audit(*map(int,sys.argv[1:])))
