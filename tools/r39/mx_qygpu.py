"""Keep feedback inference resident on GPU. Capture fixed shapes without an evaluation label."""
import os,time,json
from pathlib import Path
import numpy as np,torch
import mx_qxclock as c
from mx_qyfast import parallel
from mx_qxarena import leg,encode,tensors,choose,metrics,ensemble
from mx_flow import DIR,Task,verify,result
cpu=c.forecast
class Resident:
    def __init__(self):
        from kv_learn import setup
        setup(47120)
        self.nets=[(net.cuda().eval(),s)for net,s in ensemble("coupled")]
        self.blocks={}
        self.stream=torch.cuda.Stream()
    @torch.no_grad()
    def launch(self,d,models):
        v=d["trace"];n,g,k=v.shape[:3]
        assert (n,g)==(1,3) and k in (3,4)
        past=np.repeat(d["obs"][:,None],3,1)
        h=np.repeat(d["hidden"][:,None],3,1)
        raw=[encode(past,h,np.arange(3)[None],v[...,5:,:],s)for _,s in self.nets]
        if k not in self.blocks:
            x=[tensors(row)for row in raw]
            def call():
                y=[net(*a)[0]for (net,_),a in zip(self.nets,x)]
                return y[0]/3.+y[1]/3.+y[2]/3.
            self.stream.wait_stream(torch.cuda.current_stream())
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.stream(self.stream):
                for _ in range(6):call()
                with torch.cuda.graph(graph,stream=self.stream):value=call()
            torch.cuda.current_stream().wait_stream(self.stream)
            self.blocks[k]=graph,x,value
        graph,x,value=self.blocks[k]
        for row,a in zip(x,raw):
            for arr,v in zip(row,a):arr.copy_(torch.as_tensor(v,dtype=torch.float32),non_blocking=True)
        graph.replay()
        return value.cpu().numpy(),None
def check(model,n=12):
    nets=ensemble("coupled");errors=[];count=0;lat=[];diff=0
    for i in range(n):
        a=leg(4070031+i%2,i)
        for slots in ([0,2,5],[0,2,5,1]):
            for j in range(3):
                d={k:v[j:j+1]for k,v in a.items()}
                d["trace"]=d["trace"][:,:,slots];d["gain"]=d["gain"][:,slots]
                ref=cpu(d,nets)[0];t=time.perf_counter();z=model.launch(d,nets)[0]
                if i:lat.append(1000*(time.perf_counter()-t))
                errors.append(float(abs(z-ref).max()))
                pick=lambda x:choose(metrics(d,x),d["gain"],d["hyp"],tuple(range(1,len(slots))))
                diff+=int((pick(z)!=pick(ref)).sum());count+=1
    assert max(errors)<1.e-4 and diff==0,(max(errors),diff)
    return dict(count=count,changed=diff,gap=max(errors),ms=float(np.median(lat)))
def plan():
    q=c.plan()["clock"]
    return {"clock":Task("mx_qygpu.py",files=q.files+("mx_qxclock.py","mx_qyfast.py",
         DIR/"qyfast/clock/done.json",*tuple(DIR/"qxmenu"/f"p{4070031+i%2}_{i}"/"done.json"for i in range(12))),gpu=6000)}
if __name__=="__main__":
    c.all_steps();c.loop()
    graph=Resident();meta=check(graph)
    print("numeric checks",meta,flush=True)
    c.first=parallel;c.forecast=graph.launch
    out=Path(os.environ["MX_OUT"]);c.bench(out)
    result(dict(**json.loads((out/"result.json").read_text()),cpu=meta))
