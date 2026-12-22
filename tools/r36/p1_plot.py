"""Plot published aggregate quantities only. No raw device or parent traces."""
import os,json
from pathlib import Path
import numpy as np
import common as co
os.environ['MPLCONFIGDIR']=str(co.RUN/'tmp'/'p1_mpl')
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'svg.hashsalt':'actuatorscope-p1','svg.fonttype':'none',
    'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,
    'axes.edgecolor':'#b7c5cf','axes.labelcolor':'#374b5c','xtick.color':'#415569','ytick.color':'#415569',
    'font.size':10,'axes.titleweight':'bold','axes.titlecolor':'#163850'})
s=json.loads((co.RUN/'p1d'/'reports'/'replicate.json').read_text())['scores']
fig,axes=plt.subplots(2,3,figsize=(15.5,8.7))
fig.subplots_adjust(left=.06,right=.98,top=.82,bottom=.14,wspace=.27,hspace=.53)
fig.text(.046,.944,'Loaded reversal at 50 Hz',color='#133751',size=23,weight='bold')
fig.text(.046,.897,'P1D    /    Frozen models    /    Synthetic single-axis servo    /    4,096 independent devices per group',size=12,color='#476173')
methods={'teacher':('Reference','#27354a','-'),'physical':('Physics','#cf711c','--'),
         'gru':('Physics + GRU','#087d73','-'),'signed':('Physics + signed attention','#8b57ad',':')}
t=np.arange(1,11)*20
source=s['391032']['avg_5deg_full_preload']
for idx,title in enumerate(['Position  (deg)','Speed  (ERPM)','Equivalent current  (A)']):
    ax=axes[0,idx]
    for k,(name,color,style)in methods.items():
        y=np.array(source[k])[:,idx]
        ax.plot(t,y,style,color=color,linewidth=2.7 if k=='teacher' else 1.75,label=name)
        if k=='teacher':ax.scatter(t,y,c='white',s=24,edgecolors=color,zorder=4)
    ax.set_title(title,loc='left',pad=13)
    ax.set_xlim(-40,210);ax.set_ylim(bottom=0)
    ax.axvspan(-40,0,color='#eaf1f6');ax.axvline(0,color='#536a7d',lw=1)
    ax.set_xticks([-40,0,40,80,120,160,200])
    ax.set_xlabel('Time since prediction cut (ms)')
    ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
handles,labs=axes[0,0].get_legend_handles_labels()
fig.legend(handles,labs,frameon=False,loc='center left',bbox_to_anchor=(.53,.932),ncol=2,fontsize=11)
for ax,k,title in [(axes[1,0],'391032','Action error    /    In distribution'),(axes[1,1],'391034','Action error    /    Held-out settings')]:
    for name,(label,c,ls) in methods.items():
        if name=='teacher': continue
        ax.plot(t,s[k]['times'][name],ls,linewidth=2.4,color=c,marker='o',ms=4)
    ax.set_title(title,loc='left',pad=13)
    ax.grid(axis='y',alpha=.25);ax.set_axisbelow(True)
    ax.set_ylim(0,.31);ax.set_xticks([20,60,100,140,180,200])
    ax.set_xlabel('Prediction horizon (ms)');ax.set_ylabel('Action contrast RMS (mrad)')
ax=axes[1,2]
ax.set_title('Mean vs. worst 5% of devices',loc='left',pad=13)
for i,metric in enumerate(['primary','tail5']):
    x=[100*(1.-d['metrics']['gru'][metric]/d['metrics']['physical'][metric]) for d in s.values()]
    y=np.arange(4)+(i-.5)*.33
    ax.barh(y,x,height=.3,color=['#087d73','#617b8d'][i],label=['Mean','Worst 5%'][i])
    for pos,v in zip(y,x):ax.text(v+.17 if v>0 else v-.17,pos,f'{v:+.1f}%',va='center',ha='left' if v>0 else 'right',size=9)
ax.set_xlim(-5.5,16);ax.invert_yaxis();ax.axvline(0,color='#344758',lw=.9)
ax.set_yticks(range(4),s.keys());ax.legend(frameon=False,ncol=2,fontsize=9,loc='upper left',bbox_to_anchor=(0,1.04))
ax.set_ylim(3.5,-.91);ax.set_xlabel('GRU gain over physics (%)')
fig.text(.046,.054,'Top: mean response for 5 deg reference after full preload, group 391032. Shaded region = assumed rest. Circles are simulated samples.',color='#405667',size=10)
fig.text(.046,.027,'Bottom: errors across all six contrasts. Smaller is better. The rigid-load model has no independent shaft-torque measurement.',color='#405667',size=10)
fig.savefig(co.RUN/'p1d'/'reports'/'p1_curves.svg',metadata={'Date':None})
fig.savefig(co.RUN/'p1d'/'tmp_plot.png',dpi=95)
svg=co.RUN/'p1d'/'reports'/'p1_curves.svg'
svg.write_text('\n'.join(line.rstrip() for line in svg.read_text().splitlines())+'\n')
