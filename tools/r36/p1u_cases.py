"""Reproducible sampled-versus-fine-grid figure. These two cases are disclosed diagnostics."""
import os,sys,ctypes as ct,hashlib,fcntl,subprocess as sp,json
import numpy as np
import p1u_dense as dv
from p1u_clock import D,d,s,co,effect
TRACED=dv.EXT.replace('double *summaries,double *at_samples){','double *summaries,double *at_samples,double *track){').replace(
 'x=y;point++;',r"""
   double *base=track+((i*8+b)*(200*sub+1)+point)*3;
   base[0]=x.q;base[1]=t0;base[2]=x.i;
   base[3]=y.q;base[4]=t1;base[5]=y.i;
   x=y;point++;""")
def signature():return [co.sha(__file__),*dv.sign()]
def kernel():
    name=D/'tmp'/('trace_'+hashlib.sha256(TRACED.encode()).hexdigest()[:14]+'.so')
    if not name.exists():
        src=name.with_suffix('.cpp');src.write_text(TRACED)
        temp=name.with_suffix('.part')
        sp.run(['g++','-O3','-std=c++17','-ffp-contract=off','-fPIC','-fopenmp','-shared',str(src),'-o',str(temp)],check=True)
        temp.replace(name)
    fn=ct.CDLL(str(name)).measure
    fn.argtypes=[ct.c_int]*2+[ct.c_void_p]*6;fn.restype=None
    return fn
def exact(z,u,f,b,sub):
    n=len(u);dense=np.zeros((n,7,8,7));points=np.zeros((n,7,8,10,3))
    trace=np.zeros((n,7,8,sub*200+1,3))
    args=[np.ascontiguousarray(a,dtype='d')for a in (z,u,f[:,2],dense,points,trace)]
    kernel()(n,sub,*[v.ctypes.data for v in args])
    primary,ref=dv.simulate(z,u,f,sub)
    i=z[0,7].astype(int)
    np.testing.assert_array_equal(dense[:,i],primary[:,i])
    np.testing.assert_array_equal(points[:,i],ref[:,i])
    observed=points[0,i,[0,b]]
    values=dense[0,i,[0,b]]
    wave=trace[0,i,[0,b]]
    np.testing.assert_array_equal(observed,wave[:,20*sub::20*sub])
    np.testing.assert_allclose(abs(wave[:,:,1]).max(-1),values[:,3],atol=1.e-10)
    return wave,dict(sampled_change=effect(observed)[1].tolist(),dense_change=dv.difference(values)[1].tolist(),
         sampled_peak=abs(observed[:,:,1]).max(-1).tolist(),dense_peak=values[:,3].tolist(),time=values[:,6].tolist())
def choose():
    tag='valid';x=dv.clock.load(tag);y=dv.load(tag)
    ids=np.arange(len(y));r=x['origin']
    a=effect(x['w'])[ids,r];b=dv.difference(y)[ids,r]
    passes=(a[...,0]>.01)&(a[...,1:]<=1.e-7).all(-1)
    error=np.where(passes,b[...,3],-np.inf)
    row,action=np.unravel_index(np.argmax(error),error.shape)
    return int(row),int(action)
def studies():
    z,u,p,*_=s.sample('joint',410302,4096)
    z=d.extend(z)
    row,act=choose()
    valid=d.draw('valid')
    results={};curves=[]
    for name,index,choice,params in [('shared_peak',2586,4,(z,u,p)),('missed_peak',row,act,valid[:3])]:
        a,b,c=(v[index:index+1]for v in params)
        tests={}
        for sub in (4,8,16):curve,tests[str(sub)]=exact(a,b,c,choice,sub)
        results[name]=dict(row=index,parent=index//2,action=choice,delay_ms=a[0,[6,7]].tolist(),steps=tests)
        curves.append(curve)
    return results,curves
def plot(results,curves):
    import matplotlib as mpl
    mpl.use('Agg')
    from matplotlib import pyplot as plt
    mpl.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
       'axes.edgecolor':'#c3cdd4','axes.labelcolor':'#354254','xtick.color':'#435061','ytick.color':'#435061',
       'axes.titleweight':'bold','font.size':10,'svg.fonttype':'none','svg.hashsalt':'p1u-counterfactual'})
    fig,ax=plt.subplots(2,2,figsize=(13.2,8.0),gridspec_kw={'width_ratios':[2.55,1]})
    fig.subplots_adjust(left=.075,right=.97,top=.827,bottom=.127,wspace=.20,hspace=.48)
    fig.text(.055,.941,'A 50 Hz peak can err in either direction',size=21,weight='bold',color='#142f40')
    fig.text(.055,.895,'Same history, different commands   /   synthetic shaft torque   /   20 ms samples on a 0.0625 ms simulation grid',
        size=11.5,color='#445a69')
    colors=['#087377','#c14721']
    for i,(name,curve)in enumerate(zip(results,curves)):
        data=results[name];r=data['steps']['16']
        left,right=ax[i]
        x=np.arange(curve.shape[1])/16.
        for j,title in enumerate(('Return to zero','Alternative '+str(data['action']))):
            y=abs(curve[j,:,1])
            left.plot(x,y,color=colors[j],lw=1.8,label=title,zorder=2-j)
            left.scatter(x[320::320],y[320::320],s=35,edgecolor=colors[j],facecolor='white',lw=1.7,zorder=5)
        vals=np.array([r['sampled_peak'],r['dense_peak']])
        peak=r['time'][1]
        left.axvline(peak,color='#697f8f',ls='--',lw=1)
        left.set(xlabel='Time after command (ms)',ylabel='|Shaft torque| (N m)',xlim=(0,125),xticks=np.arange(0,121,20),
           ylim=(-.035*vals.max(),vals.max()*1.3))
        for m in range(20,121,20):left.axvline(m,color='#dee6ea',lw=.8,zorder=-2)
        left.set_title(['A    Same peak between samples','B    Missed increase between samples'][i],loc='left',pad=13)
        left.text(peak+1.2,vals.max()*1.09,f'{peak:.2f} ms',size=9.5,color='#415563')
        left.legend(loc='upper right',frameon=False,fontsize=9.5)
        for j in range(2):
            xbar=np.arange(2)+(j-.5)*.32
            bars=right.bar(xbar,vals[:,j],width=.29,color=colors[j])
            right.bar_label(bars,fmt='%.3f',padding=3,size=9.6)
        right.set_xticks(np.arange(2),['50 Hz','Fine grid'])
        right.set(ylim=(0,1.34*vals.max()),ylabel='Peak (N m)')
        right.set_title('Peak over 200 ms',loc='left',pad=13)
        for x0,delta in enumerate(vals[:,1]-vals[:,0]):
            right.text(x0,1.205*vals.max(),f'{delta:+.3f}',ha='center',size=11,color='#203947',weight='bold')
    fig.text(.055,.032,'Open circles mark the original samples. Traces show the first 125 ms. A is a disclosed GRU failure. B is a deliberately selected validation case.',
       color='#4e6575',size=10.0)
    fig.savefig(D/'reports'/'peak.svg',metadata={'Date':None})
    fig.savefig(D/'tmp'/'peak.png',dpi=100)
    svg=D/'reports'/'peak.svg'
    svg.write_text('\n'.join(row.rstrip()for row in svg.read_text().splitlines())+'\n')
    plt.close(fig)
def main():
    co.verify()
    data,curves=studies()
    plot(data,curves)
    co.write(D/'reports'/'peak.json',dict(code=signature(),cases=data,selection='B maximizes dense shaft excess among sampled-good validation actions'))
    for k,v in data.items():print(k,v['parent'],v['action'],v['steps']['16'])
if __name__=='__main__':main()
