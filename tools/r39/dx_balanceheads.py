"""Matched amount of second-stage calibration for a GRU, feature prior and linear readout.
The 384 follow-up parents have a new root and are never used to choose the corrections.
"""
from mx_dxreadscore import *
BHC_FILES=RS_FILES+("mx_dxreadscore.py","dx_balanceheads.py",DIR/"dxreadscore/summary/done.json")
BHC_SEED=4019531
BHC_SIZE=384
BHC_STEP=8
BHC_REFS=("gru","features","linear","frozen")
BHC_KEYS={"gru":"plain_pair","features":"feature_pair","frozen":"coupled_pair","linear":OCT_LIN}
BHC_TRAIN=("state","interaction")
BHC_PRIMARY=.2
BHC_LEVELS=(.05,.2,.5)
BHC_FIELDS=("force_N","drive_N","external_N","command_N","drive_command_N","external_command_N",
           "bias_N","moving_and_drive_N","feedback_N","drive_command_peak_N","shock_N","drift_gain")

def build_heads_input(d,models,linear):
    # No physics-based residual, local model, or other teacher output enters the pure GRU adaptor.
    x=d["x"];local=d["aux"][...,23];raw=x.copy();raw[...,NREAD:]=0.
    zero=np.zeros_like(d["split"])
    result0={}
    for source,key in BHC_KEYS.items():
        if source=="linear":
            q=ridge_predict_d(d,OCT_LIN,linear)[0].astype("f")
            t=np.zeros((*q.shape[:-1],7),dtype="f")
        else:q,t,_,_=emit_batch(models[key],d,False)
        b=q[...,0]
        if source=="gru":
            features=arrange_features(raw,zero,t,q,b,b,b)
        else:
            features=arrange_features(x,d["split"],t,q,b,local,local+slow_lp(b-local))
        # Last two entries carry the optional ordinary network. None of the matched variants reads them.
        features[...,-2:]=0.
        result0["v_"+source]=features
        result0["f_"+source]=b.copy()
    result0["local"]=local.copy()
    return result0

def bh_dev_batches():return list(range(0,BHC_SIZE,BHC_STEP))
def bh_data(part,limit=None):
    assert part in ("fit","confirm")
    names=windows_bs("fit")if part=="fit"else ["c"+str(i)for i in bh_dev_batches()]
    chunks=[]
    for task in names[:limit]:
        path=verify(DIR/"dxheadprep"/task,False)
        with np.load(path/"blocks.npz")as a:chunks.append(dict(a))
    return {k:np.concatenate([q[k]for q in chunks])for k in chunks[0]}

def bh_coeff():
    d=reader_bs()
    linear=dict(np.load(verify(DIR/"dxoctfit"/OCT_LIN)/"packet.npz"))
    return d,linear

def smooth_bs(error,alpha=.2):
    return error@memory_kernel(error.shape[-1],alpha).astype(error.dtype).T

def due_bs(original,increment,alpha):
    # Deposit only the part of the correction not already in a slow estimate.
    return original+(increment-smooth_bs(increment,alpha))
