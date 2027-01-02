"""Check the predicted payload vertical acceleration by direct finite differences of nominal geometry."""
from ty_forecast import *
from dx_fast import fields,Geometry
def check():
    nets=init();rows=[]
    for i,h in ((0,0),(2,1)):
        d,co=context(4940011,i,h,2,case="fit")
        table,_=hypotheses(d,co,nets)
        m=Geometry(d.q)
        for rule in ("nominal","physical4","state1"):
            p,s=table[rule]
            v=forecast_native(p,co[CUT:],schedule_open(d.cmd[CUT:]),0,initial=s,refresh=3,traces=True)["tr"][::50]
            z=load_z(v,p[108],coefficients(co[CUT:]))
            for u,y in zip(v,z):
                eps=.00012
                def height(t):
                    q=u[12:18]+t*u[18:24]+.5*t*t*u[64:70]
                    return fields(m.model,m.data,q)[47]
                est=(height(eps)-2.*height(0.)+height(-eps))/(eps**2)
                rows.append(abs(p[108]*(9.81+est)-y))
    return dict(rows=len(rows),mae=float(np.mean(rows)),peak=float(np.max(rows)))
if __name__=="__main__":print(check())
