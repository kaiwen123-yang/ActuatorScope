"""Check the first decision by rebuilding synthetic packets and every GN4 child
with separate calls to the existing observer and integrator. No hidden future used.
"""
import numpy as np
from unittest.mock import patch
from p16_shadow import data,engine,rt,SEED,shadow,samples


def direct(e,rx,plans,gain,ref,pre,drive,pid):
    q,clock=rx[-1,6:]
    source,noise=samples(pid,drive)
    with rt.Observer(e,rx[:200],plans,gain,ref,pre,cut=200,signed=False,events=False) as m:
        m.prepare(0,0)
        m.update(rx[200:])
        native,counts=shadow(m,q,clock,source,noise)
        shadow(m,q,clock,source,noise,True)
        f=m.features()
        y,_,tr=data.fam.simulate(f["state"],f["params"],
                         np.tile(plans[None,:,:17],(4,1,1)),np.tile(gain[None],(4,1)),True)
        np.testing.assert_array_equal(1000*y,f["base"][:,::7,:17])
        packets=np.zeros((7,4,4,17,8))
        nxt,prices,values=[],[],[]
        keys=[(gain[a],*plans[a,:17]) for a in range(7)]
        leaders=list(dict.fromkeys(keys))
        cyclic=[keys.index(leaders[(leaders.index(k)+1)%len(leaders)]) for k in keys]
        for a in range(7):
            with m.fork() as branch:
                branch.prepare(17,a)
                missing=np.zeros((17,8))
                missing[:,4]=1
                missing[:,0]=plans[a,:17]
                branch.update(missing)
                child=branch.features()
            np.testing.assert_array_equal(child["weight"],f["weight"])
            prices.append(child["raw_cost"])
            err0=(1000*y[:,a]-1000*ref[:17])**2
            err1=(child["base"][:,:,:183]-1000*ref[17:])**2
            values.append(np.sqrt((err0.sum(1)[:,None]+err1.sum(2))/200))
            post=np.zeros((4,4,4))
            for world in range(4):
                for r in range(4):
                    z=packets[a,world,r]
                    z[:,0]=plans[a,:17]
                    z[:,6:]=[q,clock]
                    z[:3,4]=1.
                    for t in range(3,17):
                        s=source[r,t]
                        limits=q*np.array([1.,100.])
                        z[t,[1,5]]=np.rint(tr[world,a,s,:2]/limits+noise[r,s])*limits
                        z[t,3]=.001*((t-s) if clock==1 else 2)
                        z[t,4]=float(t>3 and s==source[r,t-1])
                    with m.fork() as branch:
                        branch.prepare(17,a)
                        branch.update(z)
                        post[world,r]=branch.features()["weight"]
            nxt.append(post)
        expected=np.zeros((5,7))
        changed=np.zeros(2,int)
        for a in range(7):
            def choose(w):
                return int(sum(w[j]*prices[a][j] for j in range(4)).argmin())
            base=choose(f["weight"])
            for w in range(4):
                for r in range(4):
                    new=choose(nxt[a][w,r])
                    wrong=choose(nxt[cyclic[a]][w,r])
                    if r<2:
                        changed+=np.array([new!=base,new//7!=base//7],int)
                    for k,(index,budget) in enumerate(zip((base,new,wrong,new,new),(2,2,2,1,4))):
                        if r<budget:
                            expected[k,a]+=values[a][w,index]*f["weight"][w]/budget
        np.testing.assert_allclose(expected,native,rtol=0,atol=3e-10)
        np.testing.assert_array_equal(changed,counts)
        np.testing.assert_array_equal(expected.argmin(1),native.argmin(1))
        return float(np.max(abs(expected-native)))


def main():
    e=engine()
    data.fam._LIB=e.lib.rollout
    with patch.dict(data.SPLITS,{"p16":(SEED,128)}):
        d,pre=data.raw("p16",0,8)
    errors=[]
    for i in (0,9,18,27,36,45,54,63):
        errors.append(direct(e,d["rx"][i],d["plan"][i],d["gain"][i],d["ref"][i],
                             pre[i],i%8//2,d["parent"][i]))
    print("PASS",len(errors)*35,"opening scores; max absolute deviation mrad",max(errors))


if __name__=="__main__":
    main()
