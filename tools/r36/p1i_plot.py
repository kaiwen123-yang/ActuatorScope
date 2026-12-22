"""Aggregate-only visual and frozen support audit for P1G-H-I."""
import os,json
from pathlib import Path
import numpy as np
import common as co
os.environ['MPLCONFIGDIR']=str(co.RUN/'tmp'/'p1_mpl')
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
import p1i as trial
import p1h_verify as audit
import p1g_score as gs
from p1h_score import H
P=trial.OUT
def read(path):return json.loads(path.read_text())
def validate():
    a=read(H/'reports'/'audit.json')
    r=read(P/'scores.json')
    assert r['code']==trial.signature()
    assert a['weights']==45 and a['steps']==81408 and a['comparisons']==92
    assert a['signatures']==[co.sha(audit.__file__),co.sha(gs.H/'reports'/'results.json'),co.sha(H/'reports'/'results.json')]
    n=0
    for key,v in r['roots'].items():
        with np.load(P/(key+'_paired.npz'),allow_pickle=False)as f:
            for k,row in v['metrics'].items():
                assert len(f[k])==1024 and abs(f[k].mean()-row['mean'])<1e-11
                n+=1
            for k,row in v['comparisons'].items():
                c=gs.diff(f[k],f['expanded_graph'],10)
                assert abs(c['lower']-row['lower'])<1e-10
    print('P1I comparisons verified',n)
    return a,r
def figure(a,r):
    mpl.rcParams.update({'svg.hashsalt':'ActuatorScope-1H','svg.fonttype':'none','font.family':'DejaVu Sans',
                         'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#b5c6ce',
                         'axes.labelcolor':'#365668','xtick.color':'#354c60','ytick.color':'#354c60',
                         'font.size':10,'axes.titleweight':'bold','axes.titlecolor':'#123143'})
    fig,axs=plt.subplots(2,2,figsize=(14,9))
    fig.subplots_adjust(top=.82,bottom=.135,left=.08,right=.965,hspace=.5,wspace=.24)
    fig.text(.055,.936,'Loaded reversal with hidden contact and delay',fontsize=21,weight='bold',color='#152f4e')
    fig.text(.055,.892,'P1H    /    50 Hz observations    /    48 past packets    /    4 planned actions    /    200 ms forecast',fontsize=12,color='#465e72')
    names=dict(single=('Single friction state','#94a9b8','--'),best=('Best physical fit','#bf5f18','-'),
               gru=('GRU','#7e63ad',':'),graph=('Paired evidence graph','#008276','-'))
    t=np.arange(20,201,20)
    for ax,title,key in [(axs[0,0],'In distribution    /    393012','Hid1'),(axs[0,1],'Combined shift    /    393014','Hood1')]:
        for name,(lab,col,ls) in names.items():
            ax.plot(t,a['roots'][key]['methods'][name]['angles'],ls,c=col,lw=2.3,marker='o' if name=='graph' else None,
                    ms=4,label=lab)
        ax.set_title(title,loc='left',pad=12);ax.set_ylabel('Action contrast RMS (mrad)')
        ax.set_xlabel('Prediction horizon (ms)');ax.grid(axis='y',alpha=.25);ax.set_ylim(bottom=0)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='center right',bbox_to_anchor=(.977,.925),frameon=False,ncol=2,fontsize=10)
    ax=axs[1,0]
    roots=['Hid1','Hid2','Hood1','Hood2']
    c=read(H/'reports'/'clock.json')['results']
    lo=[c[x[1:]]['lower']for x in roots]
    pred=[a['roots'][x]['methods']['graph']['expected']for x in roots]
    y=np.arange(4)
    ax.barh(y,lo,color='#a4b5c0',height=.5,label='Clock ambiguity bound')
    ax.barh(y,np.subtract(pred,lo),left=lo,color='#008276',height=.5,label='Above bound')
    for i,k in enumerate(pred):ax.text(k+.015,i,'%.3f'%k,va='center',fontsize=10)
    ax.set_yticks(y,['393012','393013','393014','393015']);ax.set_xlim(0,1.29);ax.set_ylim(3.6,-1.0)
    ax.set_title('Conditional error over equivalent clocks',loc='left',pad=11)
    ax.legend(frameon=False,ncol=2,loc='upper left',fontsize=9)
    ax.set_xlabel('Expected RMS with the same reported history (mrad)')
    ax=axs[1,1]
    x=np.arange(3)
    for family,offset,label,col in [('original',-.18,'Original range','#b5c5cd'),('expanded',.18,'Wider range','#146a90')]:
        vals=[np.mean([r['roots'][k]['metrics'][family+'_'+m]['mean']for k in ('ood3','ood4')])for m in ('best','gru','graph')]
        rect=ax.bar(x+offset,vals,width=.34,color=col,label=label)
        ax.bar_label(rect,fmt='%.3f',padding=3,fontsize=10)
    ax.set_xticks(x,['Best physical fit','GRU','Evidence graph'])
    ax.set_title('Frozen weights    /    394014 and 394015',loc='left',pad=11)
    ax.set_ylabel('Action contrast RMS (mrad)');ax.set_ylim(0,.85)
    ax.legend(frameon=False,ncol=2,loc='upper right',fontsize=9);ax.set_xlabel('Same five mechanism hypotheses per method')
    fig.text(.055,.052,'Each line averages per-device RMS over the three changes in action. Lower is better. The clock bound uses privileged simulation information.',color='#365668')
    fig.text(.055,.029,'Top and bottom left: 2,048 synthetic devices per group. Bottom right: 1,024 per group. No physical motor or feedback controller was tested.',color='#365668')
    f=P/'p1h_summary.svg'
    fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(l.rstrip()for l in f.read_text().splitlines())+'\n')
    fig.savefig(P/'preview.png',dpi=92)
if __name__=='__main__':figure(*validate())
