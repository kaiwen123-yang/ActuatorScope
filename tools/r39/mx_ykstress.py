"""Recompute every virtual profile at the correct density. No 25..29 packet is visible in this preparation."""
from mx_ykbase import *
from mx_yhseries import (FH,streams,build,initialize,setup,loadnets)
from zp_move import record
from yf_hidden import load as load_peak,predict as hidden
from kv_learn import torch
S=tuple(dict.fromkeys(F+FH+("mx_ykbase.py","mx_ykstress.py","mx_yhseries.py","yf_hidden.py","mx_yfpredict.py",
            DIR/"ykbase/summary/done.json",DIR/"yffit/summary/done.json",DIR/"yfpredict/summary/done.json")))
N=8
def jobs():return list(range(0,len(POP),N))
def key(j):return "g"+str(j)
def models():
    setup(66922);return initialize(),loadnets(),load_peak("smooth","cpu")
def data(r,i,model):
    (m,b,n),nets,peak=model;s=sw_sample(r,i)
    prefix=history(r,i,(*FIELDS,"X","K","DG","cmd"))
    out=[]
    for ix,den in enumerate(DENS):
        x={k:q[ix]for k,q in prefix.items()}
        rates=streams(x,nets)
        ph=hidden(x["h"][None],peak)[0,...,1,:].max(1)
        updates=[]
        for h,w in enumerate(b):
            a,d=collect(s,m,w[0],r,i,den)
            np.testing.assert_array_equal(d["cmd"],x["cmd"][h])
            v,c,p,geo,*_=record(a,d,n)
            o={k:q[h]for k,q in x.items()}
            q=build(v,o,rates["joint"]["z"][h,:,43:49].astype(float))
            updates.append(q["D"])
        a={k+"_"+f:v for k,o in rates.items()for f,v in o.items()if k in ("joint","event")}
        out.append(dict(a,D=np.stack(updates),past_est=ph))
    plant.robot.cache_clear()
    v=packseq(out);assert v["D"].shape==(2,3,17,30,48)and v["past_est"].shape==(2,3,13)
    return v
def profile(r,i):
    q=key(POP.index((r,i))//N*N)
    with np.load(verify(DIR/"ykstress"/q)/(tag(r,i)+".npz"))as z:return dict(z)
def plan():
    q={key(j):Task("mx_ykstress.py",(j,),files=S+tuple(DIR/"ykbase"/tag(r,i)/"done.json"for r,i in POP[j:j+N])+
       tuple(DIR/"yffit"/("smooth"+str(n))/"done.json"for n in (66210,66211,66212)))for j in jobs()}
    q["summary"]=Task("mx_ykstress.py",("summary",),tuple(q));return q
if __name__=="__main__":
    out=Path(os.environ["MX_OUT"])
    if sys.argv[1]=="summary":
        v=[json.loads((dep(key(j))/"result.json").read_text())for j in jobs()]
        result(dict(n=sum(d["n"]for d in v),settings=sum(d["profiles"]for d in v)))
    else:
        j=int(sys.argv[1]);m=models()
        for r,i in POP[j:j+N]:np.savez(out/(tag(r,i)+".npz"),**data(r,i,m))
        result(dict(j=j,n=N,profiles=N*6*17))
