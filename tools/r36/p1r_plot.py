"""Aggregate illustrations for the offline ABC report. Kept separate from all scoring."""
import json,os
from pathlib import Path
import numpy as np
import common as co
D=co.RUN/'p1r';R=D/'reports'
os.environ['MPLCONFIGDIR']=str(D/'tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
import p1r_score as s
from p1r_score import read,TEST,C,q,tr,d
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,'axes.titleweight':'bold','axes.titlesize':12,
 'axes.titlelocation':'left','axes.titlecolor':'#122743','axes.titlepad':8,'axes.grid':True,'axes.axisbelow':True,
 'axes.grid.axis':'y','grid.color':'#dfebf1','axes.spines.top':False,'axes.spines.right':False,
 'axes.spines.left':False,'axes.edgecolor':'#d4dde7','axes.labelcolor':'#254059',
 'xtick.major.size':0,'ytick.major.size':0,'xtick.color':'#44576a','ytick.color':'#44576a',
 'legend.frameon':False,'legend.fontsize':10,'svg.fonttype':'none','svg.hashsalt':'AS-R36-P1R'})
COL={'soft':'#63788f','joint':'#1155b3','gru':'#b04711','test_only':'#ac648b','fixed':'#00795f',
     'nopair':'#6e598c','teacher':'#191d25','map':'#499d9c'}
NAME={'soft':'Physics mean','joint':'Joint ABC','gru':'GRU','test_only':'Test-only update','fixed':'Both fixed',
      'nopair':'No interaction loss','teacher':'Teacher','map':'Top hypothesis'}
def frame(head,sub):
    fig,ax=plt.subplots(2,2,figsize=(13,8.7))
    fig.subplots_adjust(left=.084,right=.966,top=.815,bottom=.091,wspace=.27,hspace=.51)
    fig.text(.042,.942,head,weight='bold',size=19,color='#172942')
    fig.text(.042,.902,sub,size=11.3,color='#40556b')
    return fig,ax.flat
def write(fig,name,footer):
    fig.text(.046,.018,footer,size=9.3,color='#476076')
    f=R/(name+'.svg')
    fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(line.rstrip()for line in f.read_text().splitlines())+'\n')
    fig.savefig(D/'tmp'/(name+'.png'),dpi=92)
    plt.close(fig)
def legend(fig,ax):
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,bbox_to_anchor=(.98,.985),loc='upper right',ncol=2,columnspacing=1.15,handlelength=2.4)
def bars(ax,head,groups,data,ylabel):
    ax.set_title(head);ax.set_ylabel(ylabel)
    for i,(k,v)in enumerate(data.items()):
        width=.80/len(data)
        ax.bar(np.arange(len(groups))+(i-(len(data)-1)*.5)*width,v,width*.9,label=NAME[k],color=COL[k])
    ax.set_xticks(np.arange(len(groups)),groups)
    ax.set_ylim(0,max(1.e-6,max(max(x)for x in data.values()))*1.15)
def results():
    a=read(R/'main.json')['roots']
    fig,ax=frame('One transition from history to prediction','P1R    /    Three training seeds    /    50 Hz inputs    /    autonomous 200 ms branches')
    groups=('normal','heavy','far','exact')
    keys=('soft','joint','gru','test_only')
    bars(ax[0],'Ordinary operation and combined shifts',['Normal','Heavy','Far','Matched'],
      {k:[a[n]['methods'][k]['main'][2]for n in groups]for k in keys},'Action-effect RMS  (mrad)')
    bars(ax[1],'Only the changing twin',['Up, early','Up, late','Down, early','Down, late'],
      {k:[a[n]['methods'][k]['changed'][i]for n in ('up','down')for i in (1,2)]for k in keys},'Action-effect RMS  (mrad)')
    bars(ax[2],'Preload sign after rest',['480 ms','1,200 ms'],
      {k:[a[n]['methods'][k]['interaction'][2]for n in ('rest24','rest60')]for k in keys},'Interaction error  (mrad)')
    ax[2].scatter([0,1],[a[n]['methods']['joint']['zero'][2]for n in ('rest24','rest60')],marker='_',color='black',s=460,lw=2)
    bars(ax[3],'Full intervention loss or no interaction loss',['Heavy','Up','Down','480 ms','1,200 ms'],
      {k:[a[n]['methods'][k]['interaction'][2]for n in ('heavy','up','down','rest24','rest60')]for k in ('joint','nopair')},'Interaction error  (mrad)')
    ax[3].legend(loc='upper center',bbox_to_anchor=(.5,-.09),ncol=2)
    legend(fig,ax[0])
    write(fig,'p1r_outcomes','Each root contains 1,024 parent pairs. Black marks show the error from predicting zero preload effect. Test-only update uses a fixed-reference training run.')
def impact():
    fig,ax=frame('When does a load change become visible?','P1R    /    Heavier load    /    Matched twin histories until the change    /    same precommitted actions')
    tag='up'
    label=d.load(tag,['truth','commands','rx','change','plans'])
    row=read(R/'main.json')['roots'][tag]['methods']
    selected=[]
    for seed in tr.SEEDS:
        with np.load(s.path(q.spec('joint',seed)))as z:selected.append(z[tag])
    y=label['truth']
    avg=np.mean([C.rms(C.effects(z)-C.effects(y))[1::2,1]for z in selected],0)
    idx=int(2*np.argsort(avg,kind='stable')[len(avg)//2]+1)
    j=np.arange(20,201,20)
    series={'teacher':y[idx],'soft':s.physical(tag)['soft'][idx],'joint':np.mean(selected,0)[idx]}
    others=[]
    for seed in tr.SEEDS:
        with np.load(s.path(q.spec('gru',seed)))as z:others.append(z[tag][idx])
    series['gru']=np.mean(others,0)
    ax[0].set_title('Reported speed, before and after the switch')
    ts=(np.arange(1,161)-label['change'][idx])*20
    for r,col,name in ((idx-1,'#596978','No change'),(idx,'#1557ac','Changed')):
        ax[0].plot(ts,label['rx'][r,:,1],lw=1.7,label=name,color=col)
    ax[0].axvline(0,color='#152136',ls=':');ax[0].set_xlim(-360,960)
    ax[0].set_xlabel('From simulated change  (ms)');ax[0].set_ylabel('Speed  (rad/s)')
    ax[0].legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.196))
    v=read(R/'evidence.json')['roots']['up']['by_lag']
    lag=sorted(map(int,v))
    ax[1].set_title('A    /    Change response across all parents')
    for k,col in [('directional_rate','#1557ac'),('false_positive','#bd4d17')]:
        ax[1].plot(lag,[100*v[str(l)][k]for l in lag],marker='o',color=col,label=k.replace('_',' '))
    ax[1].set_ylabel('Fraction  (%)');ax[1].set_xlabel('New packets');ax[1].legend(loc='center right')
    for off,name in [(1,'B    /    First cut after change'),(2,'C    /    Later action contrast')]:
        a=ax[1+off];a.set_title(name)
        for k,z in series.items():
            value=1000*(z[off,2,:,3]-z[off,0,:,3])
            a.plot(j,value,color=COL[k],label=NAME[k],marker='o'if k=='teacher'else None,
              lw=2,ls='--'if k in ('gru','soft')else '-')
        a.set_xlabel('Forecast horizon  (ms)');a.set_ylabel('Strong pulse minus zero  (mrad)')
    legend(fig,ax[2])
    write(fig,'p1r_case',f'Synthetic parent {idx//2}, median rank of the early joint error. The two forecast cuts have different plans. A is an offline directional marker, not a controller.')
    return idx//2
def info():
    fig,ax=frame('Does the extra observation change the choice?','Supplement    /    16 sensing ticks + 10 movement ticks    /    matching 520 ms budget')
    data=read(R/'value.json')['roots']
    for i,tag in enumerate(('benign','hard')):
        row=data[tag]['stats']
        labels=['Wait','Early','Late','Chosen','Masked']
        keys=('wait','early','late','active','active_masked')
        methods={'soft':'physical','joint':'joint','gru':'gru','nopair':'nopair'}
        for k,field,name,unit in [(0,'regret','Action regret','Task RMS loss  (mrad)'),(2,'full','Full tracking cost','Full RMS  (mrad)')]:
            v={c:[row[mode]['metrics']['guard'][q0][field]for q0 in keys]for c,mode in methods.items()}
            bars(ax[i+k],name+'  /  '+('ordinary'if i==0 else 'nonlinear'),labels,v,unit)
    legend(fig,ax[0])
    write(fig,'p1r_probes','512 parents per root. Masked sends the chosen pulse but hides its reports. Guarded action choice uses sampled effort constraints. No hardware was involved.')
def main():
    co.verify();signed=read(D/'state'/'secondary.json')
    assert signed['main']==co.sha(D/'state'/'audit.json')and signed['value']==co.sha(R/'value.json')
    results();idx=impact();info()
    co.write(D/'state'/'plots.json',dict(source=co.sha(__file__),example=idx,
      hashes={k:co.sha(R/(k+'.svg'))for k in ('p1r_outcomes','p1r_case','p1r_probes')}))
    print('PLOTS',idx,flush=True)
if __name__=='__main__':main()
