"""D57 report. Descriptive plots only. Requires the audited P1O predictions."""
import os,json
from pathlib import Path
import numpy as np
import common as co
D=co.RUN/'p1jo'
os.environ['MPLCONFIGDIR']=str(D/'tmp'/'mpl')
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import MaxNLocator
from p1o_score import archive,batch,tr,m,ph,controls
R=D/'reports'
C={'joint':'#0756ad','best':'#596777','gru':'#b34812','attention':'#007963',
   'cold':'#9260ae','truth':'#141d2a'}
NAME={'joint':'Joint','best':'Fitted physics','gru':'GRU','attention':'Transformer',
      'cold':'Direct joint','truth':'Teacher'}
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':12,
   'axes.titleweight':'bold','axes.titlelocation':'left','axes.titlecolor':'#162942',
   'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,
   'axes.edgecolor':'#d4dde6','axes.labelcolor':'#364760','axes.axisbelow':True,
   'axes.grid':True,'axes.grid.axis':'y','grid.color':'#dee6ef',
   'xtick.color':'#44546a','ytick.color':'#44546a','xtick.major.size':0,
   'ytick.major.size':0,'legend.frameon':False,'legend.fontsize':10,'svg.fonttype':'none',
   'svg.hashsalt':'P1JO'})
def get(k):return json.loads((R/(k+'.json')).read_text())
def start(title,sub):
    fig,axes=plt.subplots(2,2,figsize=(12,8.4))
    fig.subplots_adjust(left=.077,right=.966,top=.817,bottom=.097,hspace=.53,wspace=.22)
    fig.text(.045,.945,title,size=19,color='#102943',weight='bold')
    fig.text(.046,.903,sub,size=11,color='#3c5368')
    return fig,axes.flat
def save(fig,name,footer):
    fig.text(.045,.016,footer,size=9,color='#526477')
    fig.savefig(R/(name+'.svg'),metadata={'Date':None})
    fig.savefig(R/(name+'.png'),dpi=101)
    svg=R/(name+'.svg')
    svg.write_text('\n'.join(line.rstrip()for line in svg.read_text().splitlines())+'\n')
    plt.close(fig)
def legend(fig,ax):
    h,l=ax.get_legend_handles_labels()
    fig.legend(h,l,bbox_to_anchor=(.98,.985),loc='upper right',ncol=2,columnspacing=1.25,handlelength=2.3)
def lines(ax,x,y,k):
    opts={'joint':('o','-'),'gru':('s','--'),'attention':('^','-.'),
        'best':('D',':'),'cold':('P','--'),'truth':('o','-')}
    marker,style=opts[k]
    ax.plot(x,y,marker=marker,linestyle=style,color=C[k],lw=2.2 if k in ('joint','truth')else 1.7,
            markersize=4.2,label=NAME[k])
def scaling(table):
    fig,ax=start('Does a larger model help?','P1K    /    Fixed 3,072 updates per run     •     seed 4611     •     lower is better')
    for i,k in enumerate(('joint','gru','attention')):
        for mode,levels in enumerate([[(l,16)for l in range(6)],[(2,b)for b in (1,4,16,64)]]):
            rows=[table[tr.key(*batch.job(k,l,b))]for l,b in levels]
            x=[r['params']if mode==0 else r['n']for r in rows]
            for shift in (0,1):
                a=ax[mode+shift*2]
                y=[np.mean([r['effects'][q]for q in ('m7','joint2')])if shift else r['validation']['angle']for r in rows]
                lines(a,x,y,k)
                a.set_xscale('log')
                a.set_title(('Validation' if not shift else 'Joint shift')+('  /  131,072 training objects'if mode==0 else '  /  ~300k parameters'))
                a.set_ylabel('Action-effect RMS  (mrad)')
                if mode==0:
                    a.set_xticks([34000,100000,300000,1000000,3000000,10000000],['34k','100k','300k','1M','3M','10M'])
                    a.set_xlabel('Trainable parameters')
                else:
                    a.set_xticks([8192,32768,131072,524288],['8,192','32,768','131,072','524,288'])
                    a.set_xlabel('Training objects')
                a.minorticks_off()
    legend(fig,ax[0])
    save(fig,'p1o_scale','Synthetic data only. The two joint-shift roots each contain 1,024 objects. Single-seed sweeps do not select the primary model.')
def basis(table):
    fig,ax=start('Where does the error come from?','P1O    /    Autonomous four-command forecasts    •    50 Hz history    •    200 ms horizon')
    for i,tag in enumerate(('m7','joint2')):
        m0=table[tag]['metrics']
        a=ax[i];a.set_title('Joint shift  /  root '+str(table[tag]['seed']))
        for k in ('best','joint','gru','attention'):
            lines(a,np.arange(1,11)*20,m0[k]['by_time'],k)
        a.set_xlabel('Horizon  (ms)');a.set_ylabel('Action-effect RMS  (mrad)');a.set_ylim(bottom=0)
    a=ax[2]
    tags=['m'+str(k)for k in range(1,9)]
    a.set_title('Mechanisms  /  separate development roots')
    for i,k in enumerate(('best','joint','gru','attention')):
        a.bar(np.arange(8)+(i-1.5)*.215,[table[tag]['metrics'][k]['primary']for tag in tags],.2,color=C[k])
    a.set_xticks(np.arange(8),[x.upper()for x in tags])
    a.set_ylabel('Action-effect RMS  (mrad)')
    a=ax[3]
    a.set_title('Load change  /  128 continuous histories')
    drift=get('stream')['known_suffix_q_rms_mrad']
    x=sorted(map(int,drift))
    for k in ('best','joint','cold'):
        lines(a,x,[drift[str(j)]['physical' if k=='best'else k]for j in x],k)
    a.set_xlabel('History available  (frames)');a.set_xticks(x)
    a.set_ylabel('Absolute load RMS  (mrad)')
    a.text(.97,.63,'Purple: direct joint',ha='right',va='top',color=C['cold'],transform=a.transAxes)
    legend(fig,ax[0])
    save(fig,'p1o_profile','Upper plots average RMS across actions at each horizon. Bottom left combines all 30 coordinates first. Bottom right uses one known command suffix.')
def example():
    tag='m7';d=m.read(tag,['truth','plans','rx','commands'])
    with np.load(D/'scores'/('paired_'+tag+'.npz'))as rows:
        rank=np.argsort(rows['joint'],kind='stable')
        idx=int(rank[len(rank)//2])
    w,_,_,_,_=controls(*[ph.load(k,tag)for k in ('base','bend')])
    group={'truth':d['truth'][idx],'best':w['best'][idx]}
    for k in ('joint','gru','attention'):
        with np.load(archive(batch.job(k)))as z:group[k]=z[tag][idx]
    fig,ax=start('Loaded reversal  /  one example',f'Synthetic M7    •    parent {idx}    •    stronger reverse pulse    •    seed 4611')
    time=np.arange(1,11)*20
    for i,(j,title,unit)in enumerate([(3,'Load angle','mrad'),(4,'Shaft torque','N m'),(5,'Motor current','A'),(3,'Change relative to return-to-zero','mrad')]):
        a=ax[i];a.set_title(title)
        for k,z in group.items():
            y=(z[2,:,j]-(z[0,:,j]if i==3 else 0))*(1000 if j==3 else 1.)
            lines(a,time,y,k)
        a.set_ylabel(unit);a.set_xlabel('Horizon  (ms)')
    legend(fig,ax[0])
    save(fig,'p1o_reversal','Chosen by the median rank of the three-seed joint error on M7. The teacher channels are simulated physical quantities; the model never reads their future values.')
    return idx
def traces(idx):
    tag='m7'
    d=m.read(tag,['truth','plans','rx','commands'])
    w=controls(*[ph.load(k,tag)for k in ('base','bend')])[0]
    series={'truth':d['truth'][None,idx,:,:,:6],'best':w['best'][None,idx]}
    for k in ('joint','gru','attention'):
        runs=[]
        for seed in tr.SEEDS:
            with np.load(archive(batch.job(k,s=seed)))as z:runs.append(z[tag][idx])
        series[k]=np.stack(runs)
    fig,axes=plt.subplots(7,4,figsize=(17,16))
    fig.subplots_adjust(left=.066,right=.982,top=.913,bottom=.061,hspace=.32,wspace=.24)
    fig.text(.034,.959,'One history, four prospective commands',weight='bold',size=20,color='#162942')
    fig.text(.034,.934,'M7  /  object '+str(idx)+'    •    last 160 ms of the 48-frame input on the left    •    no observations after the cutoff',color='#354c60',size=12)
    h=np.arange(-140,1,20)
    y=np.arange(20,201,20)
    cols=('Return to zero','Reverse','Stronger reverse','Reverse then rebound')
    desc=['Reference  (mrad)','Reported angle  (mrad)','Reported speed  (rad/s)','Reported current  (A)','Load angle  (mrad)','Shaft torque  (N m)','Motor current  (A)']
    for k,label in enumerate(cols):
        for j in range(7):
            a=axes[j,k]
            a.axvspan(-160,0,color='#edf2f7',zorder=-3)
            a.axvline(0,color='#5e758c',lw=1.25)
            if j==0:
                a.set_title(label)
                a.step(np.arange(-160,201,20),1000*np.r_[d['commands'][idx,-8:],d['plans'][idx,k],d['plans'][idx,k,-1]],where='post',color='#222e44')
            else:
                scale=1000 if j in (1,4)else 1
                if j<=3:a.plot(h,d['rx'][idx,-8:,j-1]*scale,'o-',ms=3.,color='#52657e')
                else:a.text(.211,.52,'Unobserved',ha='center',va='center',transform=a.transAxes,size=9,color='#647489')
                for name,arr in series.items():
                    z=arr[:,k,:,j-1]*scale
                    if len(z)>1:a.fill_between(y,z.min(0),z.max(0),color=C[name],alpha=.14,lw=0)
                    lines(a,y,z.mean(0),name)
            if k==0:a.set_ylabel(desc[j])
            if j==6:a.set_xlabel('Time from cutoff  (ms)')
            a.set_xlim(-160,205);a.set_xticks([-120,-60,0,60,120,180])
            a.yaxis.set_major_locator(MaxNLocator(4))
    legend(fig,axes[1,0])
    save(fig,'p1o_branches','Past dots are synthetic packets. Future curves show the simulator and autonomous estimates. Bands show the range over three training seeds.')

def main():
    co.verify();audit=json.loads((D/'state'/'audit.json').read_text())
    assert audit['root_models']==540
    for k,sha in audit['artifacts'].items():assert sha==co.sha(R/(k+'.json'))
    scaling(get('capacity')['trained']);basis(get('primary')['roots'])
    idx=example();traces(idx)
    co.write(D/'state'/'charts.json',dict(id=idx,code=co.sha(__file__),audit=co.sha(D/'state'/'audit.json'),
          plots={k:co.sha(R/(k+'.svg'))for k in ('p1o_reversal','p1o_profile','p1o_scale','p1o_branches')}))
    print('Charts ready',idx)
if __name__=='__main__':main()
