"""P1P visual checks on audited summaries. SVG output only."""
import os,numpy as np,json
import common as co
D=co.RUN/'p1p';R=D/'reports'
os.environ['MPLCONFIGDIR']=str(D/'tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from p1p_score import read,q,tr,d,archive
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.4,'axes.titlesize':12.4,'axes.titlepad':10,
    'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlecolor':'#142c47','axes.axisbelow':True,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
    'axes.edgecolor':'#d4dfe7','axes.labelcolor':'#374b5d','axes.grid':True,'axes.grid.axis':'y',
    'grid.color':'#deebef','xtick.color':'#43566c','ytick.color':'#43566c',
    'xtick.major.size':0,'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':10,
    'svg.fonttype':'none','svg.hashsalt':'P1P'})
methods=('best','port','gru','attention')
title={'best':'Fitted physics','port':'Joint B','gru':'GRU','attention':'Transformer','legacy':'Prior B, retrained',
       'norest':'No rest decay','nohold':'No held evidence','unpaired':'Unpaired loss','unbounded':'No amplitude gate','free':'Untied'}
colors=dict(zip(methods,('#596c84','#1557ac','#bd4c11','#007861')))
def frame(head,note):
    fig,axs=plt.subplots(2,2,figsize=(13,8.4))
    fig.subplots_adjust(left=.075,right=.966,top=.817,bottom=.101,wspace=.22,hspace=.53)
    fig.text(.042,.945,head,size=19,color='#132840',weight='bold')
    fig.text(.042,.901,note,size=11.4,color='#405368')
    return fig,axs.flat
def save(fig,name,base,footer):
    h,l=base.get_legend_handles_labels()
    fig.legend(h,l,bbox_to_anchor=(.98,.99),loc='upper right',ncol=2,columnspacing=1.3,handlelength=2.4)
    fig.text(.043,.023,footer,size=9.3,color='#465d6d')
    f=R/(name+'.svg');fig.savefig(f,metadata={'Date':None})
    f.write_text('\n'.join(l.rstrip()for l in f.read_text().splitlines())+'\n')
    fig.savefig(D/'tmp'/(name+'.png'),dpi=92)
    plt.close(fig)
def bars(ax,head,labels,values,unit='Effect error  (mrad)'):
    ax.set_title(head)
    for i,k in enumerate(methods):
        a=ax.bar(np.arange(len(labels))+(i-1.5)*.20,values[k],.186,label=title[k],color=colors[k])
        if len(labels)<=3:ax.bar_label(a,fmt='%.2f',size=8.3,padding=3)
    ax.set_xticks(np.arange(len(labels)),labels);ax.set_ylim(0,max(max(x)for x in values.values())*1.21)
    ax.set_ylabel(unit)
def main():
    rec=read(D/'state'/'reported.json');assert rec['audit']==co.sha(D/'state'/'audit.json')
    tab=read(R/'main.json')['roots'];stream=read(R/'stream.json')
    reg=read(R/'runs.json')['models']
    fig,a=frame('Can history improve the physical forecast?','P1P   /   50 Hz inputs   /   200 ms autonomous predictions   /   lower is better')
    for i,(name,keys,labels) in enumerate([
        ('High inertia and coupled transmission',('mix1','mix2','far'),('Mix 1','Mix 2','Extrapolation')),
        ('Load changes and correctly specified physics',('load1','load2','exact'),('Heavier','Lighter','Matched'))]):
        bars(a[i],name,labels,{k:[tab[tag]['metrics'][k]['primary']for tag in keys]for k in methods})
    bars(a[2],'Opposite preloads after rest',['100 ms','340 ms','40 ms','480 ms'],
        {k:[tab[tag]['metrics'][k][x]['error']for tag in ('idle1','idle2')for x in ('short','long')]for k in methods},
        'Preload-effect error  (mrad)')
    truth=[tab[tag]['metrics']['port'][x]['target']for tag in ('idle1','idle2')for x in ('short','long')]
    a[2].scatter(range(4),truth,marker='_',s=500,lw=2,color='#101520')
    a[2].set_ylim(top=max(max(truth)*1.09,a[2].get_ylim()[1]))
    a[2].text(.96,.78,'Black marks show the zero-effect error',ha='right',va='top',transform=a[2].transAxes,color='#1a293a',fontsize=9)
    bars(a[3],'Continuous motion with inertia updates',['Before','1–8','9–40','Over 40'],
         {k:[stream['results'][('physics'if k=='best'else k)+'_adaptive'][name]['average']
          for name in ('before','early','settling','late')]for k in methods})
    a[3].set_xlabel('Reports since the change')
    save(fig,'p1p_overview',a[0],'Synthetic development. Three optimization seeds per network. Ordinary groups contain 2,048 parents, paired groups 1,024 each, continuous motion 128.')
    fig,a=frame('Training scale and memory release','Fixed final checkpoints   /   comparisons across networks use the same histories')
    fig.subplots_adjust(left=.112,wspace=.30)
    for k in methods[1:]:
        run=reg[tr.name(q.job(k))]
        a[0].plot(range(1,25),[z['valid'][1]for z in run['curve']],lw=2,color=colors[k],label=title[k])
        def shift(r):return np.mean([r['summary'][tag]['primary']for tag in ('mix1','mix2')])
        a[1].plot([1,3,10],[shift(reg[tr.name(q.job(k,l))])for l in (0,1,2)],lw=2,color=colors[k],marker='o')
    a[0].set_title('Validation, three-million-parameter class')
    a[0].set_xlabel('Whole epochs');a[0].set_ylabel('Effect error  (mrad)')
    a[1].set_title('Mean over Mix 1 and Mix 2')
    a[1].set_xlabel('Approximate trainable parameters, millions')
    a[1].set_xscale('log');a[1].set_xticks([1,3,10],['1','3','10']);a[1].minorticks_off()
    a[1].set_ylabel('Effect error  (mrad)')
    for i,(head,tag)in enumerate([('Long-rest error, 340 ms','idle1'),('Long-rest error, 480 ms','idle2')]):
        ax=a[i+2]
        labels=['port','nohold','norest','unpaired','unbounded','free']
        values=[reg[tr.name(q.job(k))]['summary'][tag]['long']['error']for k in labels]
        bars0=ax.barh(range(len(labels)),values,color=['#1557ac']+['#7a93a8']*5)
        ax.set_yticks(range(len(labels)),[title[k]for k in labels],fontsize=8.7)
        ax.bar_label(bars0,fmt='%.2f',size=9,padding=2)
        ax.axvline(tab[tag]['metrics']['port']['long']['target'],ls='--',color='#111d27')
        ax.set_xlim(0,max(max(values),tab[tag]['metrics']['port']['long']['target'])*1.18)
        ax.set_title(head);ax.set_xlabel('Preload-effect error  (mrad)');ax.invert_yaxis()
    save(fig,'p1p_scale',a[0],'Seed 4711 only. Dashed lines show the error from always predicting zero preload effect. The three-seed primary comparison is reported separately.')
    co.write(D/'state'/'plots.json',dict(source=co.sha(__file__),plots={k:co.sha(R/(k+'.svg'))for k in ('p1p_overview','p1p_scale')}))
if __name__=='__main__':co.verify();main()
