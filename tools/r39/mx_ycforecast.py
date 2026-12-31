"""Compute held system tangents with all other branches and futures hidden from each query."""
from mx_ycscene import (SOURCE,FIELDS,ARMS,task,POP,ROOTS,packseq,tag)
from mx_ybpredict import (F0,params,DIR,verify,dep,Task,Path,result,os,np,json,sys,setup,load,pack,predict,torch,export)
BMODE=("joint","direct","conditional","recurrent","static","nocross","wide","no_sensor","winner")
STRIDE=24
def reader(r,i,t,fields=None):
    with np.load(verify(DIR/"ycscene"/task(r,i,t))/"causal.npz")as b:
        return {k:b[k]for k in (b.files if fields is None else fields)}
def cut(t,j):
    x=packseq([reader(r,i,t,(*FIELDS,"X","K"))for r,i in POP[j:j+STRIDE]])
    x["W"]=x["K"]
    return pack(x,x["X"],x["K"])
def query(k,t,out):
    setup(65620);models=load(k,"cuda");diffs=[];leaks=[]
    for j in range(0,len(POP),STRIDE):
        v=cut(t,j);q=predict(v,models,"cuda",chunk=6)
        u=predict({a:y[1:3,:1]for a,y in v.items()},models,"cuda")
        e=max(float((abs(q[f][1:3,:1]-u[f])/(1.+abs(u[f]))).max())for f in ("G","W","z"))
        diffs.append(e)
        fields=dict(G=q["G"],prob=q["prob"],votes=q["votes"].transpose(0,2,1,3,4))
        if k in ("joint","direct","recurrent"):
            fields.update(M=q["W"][:,:,:,49:],z=q["z"])
        if k=="joint":fields["flow"]=q["W"][:,:,:,:43]
        leaks.append(float(abs(q["W"][:,:,:6,49:]).max()))
        np.savez(out/(str(j)+".npz"),**fields)
    assert max(diffs)<.004 and max(leaks)<1.e-7
    result(dict(kind=k,t=t,other=max(diffs),lag=max(leaks),n=len(POP),peak_mb=torch.cuda.max_memory_allocated()/1.e6))
def entry(k,t):return k+str(t)
def combos():return [(k,t)for t in ARMS for k in (BMODE if not t else ("joint","direct"))]
def plan():
    f=tuple(dict.fromkeys(F0+SOURCE+("mx_ycforecast.py",DIR/"ycscene/summary/done.json")))
    q={entry(k,t):Task("mx_ycforecast.py",(k,t),files=f+params(k)+tuple(DIR/"ycscene"/task(r,i,t)/"done.json"for r,i in POP),
                gpu=4800)for k,t in combos()}
    q["summary"]=Task("mx_ycforecast.py",("summary",),tuple(q));return q
def read(k,t,r,i,fields=None):
    h=POP.index((r,i));j=h//STRIDE*STRIDE
    with np.load(verify(DIR/"ycforecast"/entry(k,t))/(str(j)+".npz"))as b:
        return {z:b[z][h-j]for z in (b.files if fields is None else fields)}
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        rows=[json.loads((dep(entry(k,t))/"result.json").read_text())for k,t in combos()]
        export(out/"models.csv",rows);result(dict(n=len(rows),gap=max(v["other"]for v in rows),leak=max(v["lag"]for v in rows)))
    else:query(sys.argv[1],int(sys.argv[2]),out)
