"""Publish conditional forecasts for exact, history-dependent shots at 445. No control scores available."""
from mx_ykstress import POP,ROOTS,S,jobs,key,N,FIELDS,history,tag,DIR,verify,dep,result,Task,Path,os,np,json,sys,export
from mx_yjpredict import BASE,assets,setup,pack,load,predict,CUTS
from mx_flow import TOP
ORDER=("none","one","three","five","commands","measurements","winner","recurrent")
GROUP=6
F=tuple(dict.fromkeys(S+BASE+("mx_ykstress.py","mx_yjpredict.py","mx_ykforecast.py","yj_model.py",
    TOP/"experiments/r39/yk_choice.md",DIR/"yjfit/summary/done.json",DIR/"ykbase/summary/done.json")))
def blocks():return list(range(0,len(POP),GROUP))
def entry(k,j):return k+str(j)
def batches(j):
    records=[history(r,i,(*FIELDS,"K","X","arrivals"))for r,i in POP[j:j+GROUP]]
    n=len(records);field=lambda k:np.stack([x[k]for x in records])
    # Flatten only independent conditions. The network does not aggregate across rows or siblings.
    z={k:np.repeat(field(k).reshape(n*2,3,*records[0][k].shape[2:]),2,axis=0)for k in (*FIELDS,"K","X")}
    new=field("arrivals").transpose(0,1,3,2,4,5).reshape(n*4,3,5,18)
    z["W"]=z["K"]
    d=pack(z,z["X"],z["K"]);d["new"]=new-z["X"][:,:,:5,43:]
    return d
def batch(k,j,net,device="cuda"):
    d=batches(j)
    q=predict(d,net,device,chunk=4)
    cut=CUTS.get(k,3)
    masked={a:v[:4].copy()for a,v in d.items()}
    masked["new"][:,:,cut:]+=1.
    one=predict(masked,net,device,chunk=4)
    gap=float(abs(q["G"][:4]-one["G"]).max())
    single=predict({a:v[:1,:1]for a,v in d.items()},net,device)
    delta=float((abs(q["G"][:1,:1]-single["G"])/(1.+abs(single["G"]))).max())
    assert not q["W"][:,:,:6,49:].any() and gap==0. and delta<1.e-3,(gap,delta)
    f=lambda v:v.reshape(GROUP,2,2,3,*v.shape[2:])
    return dict(G=f(q["G"]),votes=f(q["votes"].transpose(0,2,1,3,4)),
           z=f(q["z"]),J=f(q["W"][:,:,:,30:43]),M=f(q["W"][:,:,:,49:])),gap,delta
def run(k,out):
    setup(66927);net=load(k,"cuda");g=[];e=[]
    for j in blocks():
        q,a,b=batch(k,j,net);g.append(a);e.append(b)
        np.savez(out/(str(j)+".npz"),**q)
    result(dict(kind=k,n=len(POP),cut=CUTS.get(k,3),future=max(g),sibling=max(e)))
def read(r,i):
    h=POP.index((r,i));j=h//GROUP*GROUP
    a={}
    for k in ORDER:
        with np.load(verify(DIR/"ykforecast"/k)/(str(j)+".npz"))as p:a[k]={f:p[f][h-j]for f in p.files}
    return a
def plan():
    f=F+tuple(DIR/"ykbase"/tag(r,i)/"done.json"for r,i in POP)
    q={k:Task("mx_ykforecast.py",(k,),files=f+assets(k),gpu=6100)for k in ORDER}
    q["summary"]=Task("mx_ykforecast.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        a=[json.loads((dep(k)/"result.json").read_text())for k in ORDER]
        export(out/"models.csv",a);result(dict(n=len(a),future=max(v["future"]for v in a),other=max(v["sibling"]for v in a)))
    else:run(sys.argv[1],out)
