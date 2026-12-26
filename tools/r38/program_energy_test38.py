"""Manufactured four-history checks for U signed action responses and independent pair scoring."""
import numpy as np
import program_report38 as report
import program_score38 as score


def run():
    tag=report.TEST[-1]
    rng=np.random.default_rng(3899925)
    make=lambda *shape:rng.normal(0,.03,size=shape)
    n=1024
    p=dict(open=make(4,n,8,10,6).astype("f"),sequence=make(4,n,3,50,7).astype("f"),
           expected=make(4,n,3,5).astype("f"),external=make(4,n).astype("f"))
    h=dict(truth=make(4,n,8,10,6).astype("f"),sequence=make(4,n,3,50,7),grid=abs(make(4,n,3,50,6)))
    h["sequence"][...,:,0,0]=p["sequence"][...,:,0,0]
    ref=make(n,50)
    z=make(n,31)
    z[:,16]=159
    energy=[]
    for i,kind in enumerate(report.KINDS):
        a=report.calculate(tag,i,"fixture",1,p,h,ref,z,energy)
        q=score.measures(report.pred.profile(p,i),h["truth"][i],report.pred.profile(h,i),ref,z[:,23])
        q["incorrect_sign"]=1.-q["external_sign"]
        if i:
            for j,k,scale in ((3,"q_mrad",1.e3),(4,"shaft_Nm",1.)):
                v=p["open"][i].astype("d")-p["open"][0].astype("d")
                b=h["truth"][i].astype("d")-h["truth"][0].astype("d")
                q["factor_"+k]=score.difference(v,b,j,scale)
                q["amplitude_factor_"+k]=score.difference(v,0.*b,j,scale)
                q["zero_factor_"+k]=score.difference(0.*v,b,j,scale)
        for key,arr in a.items():
            np.testing.assert_allclose(arr,q[key],atol=1.e-10,rtol=1.e-10)
            for size in (24,120,240,448,1120):
                x=[arr,rng.uniform(0.,1.,512),arr[::-1]]
                y=[*reversed(x[:2]),np.zeros(512)]
                d=score.compare_case(tag,kind,key,x,y,size)
                report.test_row(d,x,y)
    assert len(energy)==14
    y=rng.normal(size=(17,8,6))
    for scalar,improvement in ((0.,0.),(-1.,-3.),(2.,0.),(1.,1.),(.5,.75)):
        a=report.energy(tag,kind,"fixture",1,"program","q_mrad",y,y*scalar)
        np.testing.assert_allclose(a["relative_improvement"],improvement,atol=1.e-12)
    print("passed",len(energy),flush=True)


if __name__=="__main__":
    run()
