"""Independent Python/C++ comparison for AS-P13C. No model fitting on outcomes."""
from pathlib import Path
from time import perf_counter_ns as clock
import argparse

import numpy as np

from p13_runtime import Engine, Observer, sim
from p11_physics import select, refine, history, tape
from p12_identify import improve


def trial(engine, n=32, cut=223):
    raw=sim.load("validation")
    sim._LIB=engine.lib.rollout
    ref, plan, gain, rx=[raw[k][:n] for k in ("ref","plan","gain","rx")]
    cmd=np.concatenate([sim.design(i+512)[0] for i in range(n//8)])
    np.testing.assert_array_equal(cmd,rx[:,:,0])
    masked=rx.copy()
    masked[:,cut:,1:]=np.nan
    masked[:,cut:,4]=1
    masked[:,cut:,3]=.002
    bank=select(masked,"known",4)
    bank[::4]=refine(masked,bank[::4])
    fitted=improve(np.repeat(masked,4,0),bank).reshape(n,4,16)
    errors=[]
    elapsed=[]
    for i in range(n):
        begin=clock()
        with Observer(engine,rx[i,:cut],plan[i],gain[i],ref[i],cmd[i,cut:],cut) as context:
            context.reserve(0,0)
            stamp=clock()
            context.plan()
            stage=clock()
            context.derivatives()
            start=clock()
            choice=context.update(rx[i,cut:])
            end=clock()
            details=context.features()
            elapsed.append(np.diff([begin,stamp,stage,start,end])/1.e6)
            invalid=details["rx"][:,4]!=0
            assert not details["A"][:,invalid].any() and not details["innovation"][:,invalid].any()
            z=details["params"]
            fit_delta=np.max(np.abs(fitted[i]-z))
            actual=tape(np.repeat(rx[i:i+1],4,0),z,np.repeat(plan[i:i+1],4,0),np.repeat(gain[i:i+1],4,0))
            diag=np.arange(7)*8
            for key in ("A","state","innovation"):
                np.testing.assert_allclose(details[key],actual[key],rtol=2.e-8,atol=1.e-8,err_msg=key)
            for key in ("B","events","base"):
                expected=actual[key]*(1000 if key=="base" else 1)
                np.testing.assert_allclose(details[key][:,diag],expected,
                                           rtol=2.e-8,atol=1.e-8,err_msg=key)
            y,x,_=sim.simulate(details["state"],z,np.repeat(plan[i:i+1,:,:17],4,0),
                                np.repeat(gain[i:i+1],4,0))
            tail=sim.simulate(x.reshape(-1,19),np.repeat(z,7,0),
                np.repeat(plan[i:i+1,:,17:],28,0),np.repeat(gain[i:i+1],28,0))[0]
            all_y=np.concatenate([np.repeat(y,7,1),tail.reshape(4,49,183)],-1)*1000.
            np.testing.assert_array_equal(details["base"],all_y)
            A=.1*details["A"].reshape(4,240,4)
            L=np.linalg.solve(A.transpose(0,2,1)@A+np.eye(4),A.transpose(0,2,1))
            B=.1*(details["B"]-details["B"][:,:1]).reshape(4,-1,4)
            r=details["innovation"].clip(-6,6).reshape(4,240,1)
            direct=12.*np.tanh((-(B@L@r)/12.).reshape(4,49,20))
            np.testing.assert_allclose(details["signed"],direct,atol=2.e-8,rtol=2.e-8)
            assert not direct[:,0].any()
            q=all_y+np.repeat(direct,10,axis=2)
            cost=np.sqrt(np.mean((q-ref[i]*1000)**2,axis=-1))
            np.testing.assert_allclose(cost,details["cost"],atol=1.e-8,rtol=1.e-8)
            assert (details["weight"]@cost).argmin()//7==choice
            errors.append((fit_delta,np.max(np.abs(cost-details["cost"]))))
    print("cut",cut,"n",n,"max deviations fit/cost",np.max(errors,0),
          "fit >1e-4",int((np.array(errors)[:,0]>1e-4).sum()),flush=True)
    print("stages median/p99/max",np.quantile(elapsed,[.5,.99,1.],axis=0),flush=True)
    return np.array(errors)


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--build",type=Path,default=Path("local/p13/control/build"))
    cli.add_argument("--cut",type=int,nargs="+",default=[223,200])
    args=cli.parse_args()
    eng=Engine(args.build)
    for cut in args.cut:
        result=trial(eng,cut=cut)
        assert result[:,0].max()<1.e-4, "independent GN fit disagreement"
