"""Post-hoc first-action interventions in the largest paired wins and losses."""
import numpy as np
from p17_drive import OUT, sample, build
from p17_score import TEST


def one(e, d, pre, src, z, i, forced, method):
    from p16_shadow import SelectedPlant,rt
    plant=SelectedPlant(d,i)
    plant.source,plant.noise=src[i],z[i]
    plant.stale=np.diff(src[i],prepend=-1)==0
    plant.stale[:3],plant.stale[3]=True,False
    rx,plan,gain,ref=[d[k][i] for k in ("rx","plan","gain","ref")]
    packet=rt.packets(rx[200:],40)
    a,b,c=np.empty((49,200)),np.empty((4,16)),np.empty(4)
    actions,ys,last=[],[],0
    with rt.Observer(e,rx[:200],plan,gain,ref,pre[i],cut=200,signed=False,events=False) as m:
        assert e.lib.drive17_init(m.ptr,packet.ctypes.data,method)==(200 if method==0 else 240)
        for t in range(0,200,17):
            j=e.lib.drive17_next(m.ptr,t,last,packet.ctypes.data,method,a.ctypes.data,
                                 b.ctypes.data,c.ctypes.data)
            assert 0<=j<49
            last=j//7 if t else forced
            actions.append(last)
            raw,y=plant.step(last)
            ys.append(y)
            packet=rt.packets(raw,len(raw))
    return np.array(actions,dtype=np.uint8),np.concatenate(ys)


def main():
    from p16_shadow import replay
    e=build()
    result={}
    for p in TEST:
        with np.load(OUT/f"p17_{p}.npz",allow_pickle=False) as f:
            delta=f["cost"][:,4]-f["cost"][:,0]
            for tag,idx in (("loss",delta.argmax()),("win",delta.argmin())):
                offset=int(idx//64)*8
                i=int(idx%64)
                d,u,s,z,digest=sample(p,offset)
                assert digest==f["inputs"][offset//8]
                data=[one(e,d,u,s,z,i,j,method) for method in (0,4) for j in range(7)]
                acts,y=map(np.stack,zip(*data))
                single={k:d[k][i:i+1] for k in ("cut","params","plan","gain")}
                np.testing.assert_array_equal(replay(single,acts[None])[0],y)
                a,b=f["pairs"][idx,[0,4],0]//7
                np.testing.assert_array_equal(acts[[a,7+b]],f["pairs"][idx,[0,4]]//7)
                np.testing.assert_array_equal(y[:7,:17],y[7:,:17])
                ref=d["ref"][i]
                rms=np.sqrt(((y-ref)**2).mean(1))*1000
                np.testing.assert_allclose(rms[[a,7+b]],f["cost"][idx,[0,4]],rtol=0,atol=1e-10)
                label=f"{p}_{tag}"
                result[label+"_y"]=y
                result[label+"_a"]=acts
                result[label+"_ref"]=ref
                print(label,idx,a,b,rms[[a,b,7+a,7+b]],flush=True)
    np.savez_compressed(OUT/"p17_cases.npz",**result)


if __name__=="__main__":
    main()
