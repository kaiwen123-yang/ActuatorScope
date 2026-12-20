"""Read torque and current from estimated branch dynamics. Simulation only."""
import argparse
import json
from pathlib import Path
from time import monotonic
import numpy as np
from p18_axis import OUT, WORK, N, CASES, sample, build, config, hash_file

DIR=WORK/"torque"
K=.5994
METHODS=("gn4","grid","halton")
HORIZONS=(17,200)
METRICS=("iq_A","drive_Nm","shaft_Nm","shaft_delta_Nm","drive_as_shaft_Nm",
         "held_as_shaft_Nm","true_drive_as_shaft_Nm","held_iq_A","shaft_rms_Nm")


def fixture():
    return dict(config=config(),code=hash_file(Path(__file__)),windows=list(HORIZONS),
                methods=list(METHODS),metrics=list(METRICS),K=K)


def mechanics(x,p,plan,gain):
    from p16_shadow import data
    y,end,tr=data.fam.simulate(x,p,plan,gain,True)
    a,i,q,v,w=[tr[:,:,:,j] for j in (0,1,2,5,8)]
    gap=p[:,None,None,6]
    g=np.tanh((a-q)/np.where(gap>0,gap,1.))
    g=np.where(gap>0,g,1.)
    shaft=160.*(a-q-gap*g)+.28*g*g*(v-w)
    # Angle in the trace is pre-tick. The output array is post-tick.
    np.testing.assert_array_equal(q[:,:,1:],y[:,:,:-1])
    np.testing.assert_array_equal(y[:,:,-1],end[:,:,2])
    assert np.isfinite(shaft).all()
    return i,shaft,y


def predict(e,rx,plan,gain,ref,pre,method):
    from p16_shadow import rt
    packet=rt.packets(rx[200:],40)
    forecast,par,w=np.empty((49,200)),np.empty((4,16)),np.empty(4)
    with rt.Observer(e,rx[:200],plan,gain,ref,pre,cut=200,signed=False,events=False) as m:
        cut=(e.lib.axis18_init(m.ptr,packet.ctypes.data) if method==8 else
             e.lib.drive17_init(m.ptr,packet.ctypes.data,method))
        assert cut==(200 if method==0 else 240)
        j=e.lib.drive17_next(m.ptr,0,0,packet.ctypes.data,4 if method==8 else method,
                             forecast.ctypes.data,par.ctypes.data,w.ctypes.data)
        assert 0<=j<49
        m.ready=True
        features=m.features()
        state=features["state"].copy()
    np.testing.assert_array_equal(par,features["params"])
    current,shaft,y=mechanics(state,par,np.tile(plan[None],(4,1,1)),np.tile(gain[None],(4,1)))
    avg=lambda x:np.einsum("n,njk->jk",w,x)
    np.testing.assert_allclose(avg(y)*1000,forecast[::8],atol=1e-9,rtol=0)
    return avg(current),avg(shaft)


def score(i,t,pred_i,pred_t,held,horizon):
    def rms(x):
        return np.sqrt(np.mean(x[...,:horizon]**2,axis=(-2,-1)))
    def delta(x):
        return x[:,:,1:]-x[:,:,:1]
    di=pred_i-i[:,None]
    dt=pred_t-t[:,None]
    broadcast=lambda a:np.broadcast_to(a[:,None],(len(a),3))
    return np.stack([rms(di),rms(K*di),rms(dt),rms(delta(dt)),rms(K*pred_i-t[:,None]),
                     broadcast(rms(K*held-t)),broadcast(rms(K*i-t)),broadcast(rms(held-i)),
                     broadcast(rms(t))],axis=-1)


def run(e,panel,offset):
    start=monotonic()
    d,pre,_,_,digest,latent=sample(panel,offset)
    ni,nt=np.empty((64,3,7,200)),np.empty((64,3,7,200))
    held=np.empty((64,1,1))
    for k in range(64):
        rx=d["rx"][k]
        held[k,0,0]=rx[rx[:,4]==0,5][-1]
        for col,method in enumerate((0,4,8)):
            fields=[d[h][k] for h in ("rx","plan","gain","ref")]
            ni[k,col],nt[k,col]=predict(e,*fields,pre[k],method)
    # Score after the three sets of predictions have been fixed.
    current,shaft,_=mechanics(d["cut"],d["params"],d["plan"],d["gain"])
    stats=np.stack([score(current,shaft,ni,nt,held,h) for h in HORIZONS],axis=1)
    assert np.isfinite(stats).all()
    print(panel,offset,"PASS",round(monotonic()-start,2),flush=True)
    return dict(stats=stats,inputs=np.array([digest]),plant=np.array([latent]))


def part(panel,i,e=None):
    p=DIR/f"{panel}_{i}.npz"
    meta=p.with_suffix(".json")
    info=dict(cfg=fixture(),panel=panel,start=i)
    if not meta.exists() and e is not None:
        out=run(e,panel,i)
        with p.with_suffix(".tmp").open("wb") as f:
            np.savez_compressed(f,**out)
        p.with_suffix(".tmp").replace(p)
        meta.write_text(json.dumps(dict(info,sha=hash_file(p))))
    assert json.loads(meta.read_text())==dict(info,sha=hash_file(p))
    with np.load(p,allow_pickle=False) as f:
        return {k:f[k] for k in f.files}


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",type=int,default=1)
    cli.add_argument("--worker",type=int,default=0)
    cli.add_argument("--collect",action="store_true")
    args=cli.parse_args()
    if args.collect:
        results={}
        with np.load(OUT/"p18_axis.npz",allow_pickle=False) as ctrl:
            for name in CASES:
                blocks=[part(name,i) for i in range(0,N,8)]
                for k in ("inputs","plant"):
                    np.testing.assert_array_equal(np.concatenate([b[k] for b in blocks]),ctrl[name+"_"+k])
                results[name]=np.concatenate([b["stats"] for b in blocks])
        dest=OUT/"p18_torque.npz"
        np.savez_compressed(dest,**results)
        dest.with_suffix(".json").write_text(json.dumps(dict(fixture(),sha=hash_file(dest),
            axis=hash_file(OUT/"p18_axis.npz")),sort_keys=True,indent=2)+"\n")
        print("PASS torque and control matched")
    else:
        assert 0<=args.worker<args.jobs
        DIR.mkdir(parents=True,exist_ok=True)
        e=build()
        tasks=[(name,i) for i in range(0,N,8) for name in CASES]
        for name,i in tasks[args.worker::args.jobs]:
            part(name,i,e)
