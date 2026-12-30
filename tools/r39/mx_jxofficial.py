"""Run the upstream Flax OMX current-force estimator unmodified, reusing development files only."""
import sys,os,hashlib,importlib.metadata as md
from jx_omx import UP_DIR,DIGEST,PIN,manifest,SOURCE,MIRROR,validation_arrays,git_digest,OMX_FILES
from mx_flow import DIR,digest,result,Task,verify_graph
from core38 import save
from pathlib import Path
import numpy as np
import yaml
RELEASE=UP_DIR/"omx_force_sensor.pkl"
BLOBS={"configs/force_sensor.yaml":"0667fe9399587dfb1f5a87850a976967cee5839c",
       "evaluate_actuator.py":"77867d02fdcc90c669a624e006d09d8bb8e214db",
       "infer_actuator.py":"efe622994f04be577cc239b7dd5cbc2ab0f3482c",
       "models/__init__.py":"61b58f8cfc040baaaaa8031e2b8a902e7700962f",
       "models/base.py":"0fee71a07884e6457762819e26a1e484688449c2",
       "models/gru.py":"aeaf2f7a9b99ea52947b834b3591acdf6ef32ea1",
       "models/lnn.py":"cc8098294b3e433defc65536f651805a1fa149d5",
       "models/lstm.py":"995e4d1c01166340c1cd148a11933f027dc7b676",
       "models/mlp.py":"b1fb38f39db6a9f2f5388cb3f653717b6124f6dd",
       "models/transformer.py":"56789a798f4a52519e2e63a195a33dc3282b9177"}

def verify_sources():
    for file,h in BLOBS.items():assert git_digest(UP_DIR/file)==h,file
    assert RELEASE.stat().st_size==11567807 and digest(RELEASE)==DIGEST
    assert not (UP_DIR/"__init__.py").exists()
    assert not any((UP_DIR/k).exists()for k in ("jax","flax","pandas","mujoco","jax.py","flax.py","pandas.py","mujoco.py"))

def api():
    verify_sources()
    os.environ["JAX_PLATFORMS"]="cpu"
    extra=UP_DIR.parent/"api"
    if extra.is_dir():sys.path.insert(0,str(extra))
    import mujoco
    if (extra/"mujoco/mjx").is_dir():mujoco.__path__.append(str(extra/"mujoco"))
    sys.path.insert(0,str(UP_DIR))
    import infer_actuator as inf
    import evaluate_actuator as ev
    import models
    assert Path(models.__file__).resolve()==(UP_DIR/"models/__init__.py").resolve()
    config=yaml.safe_load(SOURCE.read_text());config["use_ema_params"]=False
    model,params,n,w,norm=ev.load_model(str(RELEASE),config)
    assert (n,w)==(8,36)and norm is not None
    return ev,inf,config,model,params,norm

def replay(out=None):
    ev,inf,cfg,net,weights,norm=api()
    import jax
    import jax.numpy as jnp
    cache=jnp.zeros((8,36),dtype=jnp.float32)
    predict,one=inf._build_force_only(net,cfg,norm,"omx")
    data=validation_arrays();values=[];errors=[];step=[];future=[]
    raw=manifest()[96:]
    for idx,filename in enumerate(raw):
        if out is None and idx>0:break
        v=ev.load_csv_data(str(MIRROR/filename),float(cfg.get("current_lowpass_alpha",0.)))
        def official(rec):
            return np.stack([ev.build_features(rec["goal_positions"][i],rec["positions"][i],rec["aperture"][i]*1000.,
                         rec["currents"][i],rec["velocities"][i],rec["volts"][i],rec["temps"][i],rec["goal_aperture"][i])
                         for i in range(rec["n_samples"]-1)]).astype("f")
        x=official(v)
        other=official(dict(v,forces=np.ones_like(v["forces"])*99.))
        np.testing.assert_array_equal(other,x)
        expected=data["x"][data["rec"]==96+idx]
        errors.append(float(abs(x-expected).max()))
        np.testing.assert_allclose(x,expected,rtol=3.e-6,atol=1.e-5)
        y=np.asarray(predict(weights,cache,jnp.asarray(x))[1])
        assert y.shape==(len(x),3)and np.isfinite(y).all()
        carry=(cache,weights);q=[]
        for z in x[:17]:
            carry,val=one(carry,jnp.asarray(z));q.append(np.asarray(val[1]))
        step.append(float(abs(np.stack(q)-y[:17]).max()))
        u=x.copy();u[31:]=0.
        alt=np.asarray(predict(weights,cache,jnp.asarray(u))[1])
        future.append(float(abs(y[:31]-alt[:31]).max()))
        values.append(y);print(idx,len(x),step[-1],future[-1],flush=True)
    assert max(step)<.0001 and max(future)<1.e-6
    if out is not None:
        f=np.concatenate(values)
        assert len(f)==len(data["x"])
        save(out/"prediction.npz",force=f)
        result(dict(revision=PIN,checkpoint_sha256=DIGEST,upstream=BLOBS,platform=jax.devices()[0].platform,
               versions={k:md.version(k)for k in ("jax","jaxlib","flax","pandas","mujoco-mjx")},
               packets=len(f),files=len(raw),features_gap=max(errors),packet_gap=max(step),future_gap=max(future),
               options=dict(use_ema=False,force_only=True,robot="omx"),test_files_used=0))

def plan():
    verify_graph("jxomxdata",True);verify_sources()
    files=OMX_FILES+tuple(UP_DIR/k for k in BLOBS)+(RELEASE,DIR/"jxomxdata/prepare/done.json")+tuple(MIRROR/r for r in manifest()[96:])
    return {"official":Task("mx_jxofficial.py",files=files,cpu=3)}
if __name__=="__main__":replay(Path(os.environ["MX_OUT"]))
