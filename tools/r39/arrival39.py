"""Same branch objective. Separate conditioning of the outgoing command from its physical delivery."""
from base39 import *
import torch as t
import branch39 as prior
import arrival_step39 as split
from arrival_step39 import ROOT,R

MODES=("arrival","clock","before","carry","reset","nodiff","individual","single")
CORRECT=tuple(m for m in MODES if m!="clock")


def source():
    return {**prior.source(),**split.source(),**signed(__file__)}


def files(method,s):
    assert method in MODES and s in SEEDS
    f=ROOT/"model"/f"{method}_{s}.pt"
    return f,f.with_suffix(".resume"),f.with_suffix(".json")


class Branch(prior.Branch):
    def __init__(self,m):
        assert m in MODES
        super().__init__(m if m in ("reset","nodiff","individual","single")else "inside")
        self.timing=m

    def frame(self,z,h,prev,seen,cmd):
        assert z.shape[:-1]==h.shape[:-1]==cmd.shape==prev.shape
        early,depart=self.update_coefficients(z,prev,prev,seen,h)
        if self.timing=="before":
            out=prior.flow.step(early,prev,cmd)
            memory=depart
        else:
            late,memory=self.update_coefficients(z,cmd,prev,seen,h)
            if self.timing=="carry":
                out=prior.flow.step(early,prev,cmd)
            elif self.timing=="clock":
                alltime=t.cat((late[...,:14],early[...,14:15],late[...,15:]),-1)
                out=prior.flow.step(alltime,prev,cmd)
            else:
                out=split.step(early,late,prev,cmd)
        state=t.cat((out[...,11:],z[...,8:]),-1)
        return state,memory,out[...,:11]


def fetch(m,s):
    f,_,r=files(m,s)
    info=read(r)
    assert info["weight"]==sha(f)and all(info["source"][k]==v for k,v in source().items())
    result=Branch(m)
    result.load_state_dict(t.load(f,map_location="cpu",weights_only=True))
    return result.cuda().eval()
