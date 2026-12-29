"""Correct feature adapter for the split-ridge baseline and rerun all frozen forecasts.
The first attempt used the estimator name where the history constructor expected a tap layout name.
"""
from mx_dxwavescore import *
CHECK_F=W_SCORE+("mx_dxwavescore.py",)

def linear_forecast(style,out):
    setup(41260);w=wave_linear(style);gap=0.
    for label in ("wave","old"):
        if style=="previous"and label=="old":continue
        data,_,_=retrieval(label,"features")
        x,p=choose_channels(data,"split_lag")
        h=block_lag(torch.as_tensor(x,dtype=torch.float64).flatten(0,1),3)
        assert h.shape[-1]==w.shape[0]==595
        # Cross-check against the original three-tap DX38 construction on independently indexed rows.
        ref,_=regressors({k:v[:4]for k,v in data.items()},"ridge_split")
        m=h.numpy().reshape(*x.shape[:3],-1)
        np.testing.assert_array_equal(m[:4],ref)
        # Matrix multiply in chunks so the existing controller baseline is also checked.
        s=p+(h.numpy()@w).reshape(p.shape)
        gap=max(gap,float(abs(s[:4]-(p[:4]+ref@w)).max()))
        assert gap<1.e-8 and np.isfinite(s).all()
        save(out/(label+".npz"),state=s.astype("f"))
    result(dict(style=style,method="ridge_split",prefix=0.,matching=gap,width=int(len(w))))

def plan():
    verify_graph("dxwavefit",True)
    jobs={code_w(a,k):Task("mx_dxwavecheck.py",(a,k),files=CHECK_F)for a in REGIMES for k in W_MODELS}
    jobs["summary"]=Task("mx_dxwavecheck.py",("summary",),tuple(jobs))
    return jobs
if __name__=="__main__":
    op=sys.argv[1];out=Path(os.environ["MX_OUT"])
    if op=="summary":summary_wave(out)
    elif sys.argv[2]=="ridge_split":linear_forecast(op,out)
    else:forecast(op,sys.argv[2],out)
