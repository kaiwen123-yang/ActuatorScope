"""Generate public, denominator-labelled figures on D57. Tables are the sole source for plotted data."""
from wz_figure import plt,Rectangle,ROOT,rows,BytesIO,base64,sys
import numpy as np
DARK="#132f42";GREEN="#006f65";LIGHT="#dff3ed";AMBER="#b34d1d";BLUE="#275fb3";GREY="#526779";RULE="#dce5eb"
def read(name,**test):
    return [r for r in rows(name)if all(r[k]==str(v)for k,v in test.items())]
def get(name,**test):
    x=read(name,**test)
    if len(x)!=1:raise ValueError((name,test,len(x)))
    return x[0]
def sheet(h,over,title):
    plt.rcParams.update({"font.family":"DejaVu Sans","svg.hashsalt":"r39_yy20270101","svg.fonttype":"none",
                         "font.size":10,"text.color":DARK,"axes.labelcolor":DARK,"xtick.color":GREY,"ytick.color":DARK})
    fig=plt.figure(figsize=(12,h),facecolor="white")
    def txt(x,y,s,fs=11,color=DARK,b=False,align="left"):
        fig.text(x,y,s,ha=align,va="center",color=color,size=fs,weight="bold"if b else "normal")
    def rect(x,y,w,h,c):fig.add_artist(Rectangle((x,y),w,h,lw=0,color=c,transform=fig.transFigure,zorder=0))
    txt(.055,.958,"ACTUATORSCOPE     /     R39     /     "+over,10,GREEN,True)
    txt(.055,.904,title,20,DARK,True)
    rect(.055,.860,.89,.0015,RULE)
    return fig,txt,rect
def factorial():
    fig,t,b=sheet(9,"OFFLINE CONTROL    ·    446 + 447","Where did the extra full passes come from?")
    s=lambda g,k:get("yl_new_scores",group=g,method=k)
    n=int(s("all","coarse")["n"])
    t(.055,.816,f"A     Full passes out of {n} systems",14,DARK,True)
    t(.055,.773,"All 12 conditions must pass on every system counted. Both switches retain the original state estimator.",10.5,GREY)
    for j,title in enumerate(("No added B","With added B")):t(.342+j*.196,.714,title,11,DARK,True,"center")
    v=[]
    for j,caption in enumerate(("C metric off","C metric on")):
        t(.055,.630-j*.133,caption,12,DARK,True)
        group=[]
        for i,k in enumerate((("both_off","no_metric"),("no_model","coarse"))[j]):
            h=s("all",k);count=int(h["joint"]);group.append(count)
            x=.342+.196*i;y=.630-.133*j
            color=GREEN if (i and j)else LIGHT
            b(x-.092,y-.061,.184,.122,color)
            t(x,y+.015,str(count),24,"white"if color==GREEN else DARK,True,"center")
            t(x,y-.032,str(h["task"])+" task passes",9.5,"white"if color==GREEN else GREY,False,"center")
        v.append(group)
    q=get("yl_new_contrasts",group="all",method="BC_interaction",metric="joint")
    t(.674,.680,"Interaction in full passes",11,DARK,True)
    diff=v[1][1]-v[1][0]-v[0][1]+v[0][0]
    assert abs(diff/n-float(q["delta"]))<1.e-8
    t(.674,.617,f"{100*diff/n:+.2f} pp",22,GREEN,True)
    t(.674,.566,"95%% interval  [%+.2f, %+.2f] pp"%(100*float(q["low"]),100*float(q["high"])),10,GREY)
    t(.674,.491,"Matched planned amplitude",10.5,DARK,True)
    a=get("yl_new_contrasts",group="all",method="match_model",reference="match_physics",metric="joint")
    t(.674,.452,"+"+a["higher"]+" gained, "+a["lower"]+" lost",11,BLUE,True)
    b(.055,.404,.89,.0016,RULE)
    t(.055,.36,"B     Transfer by drive family",14,DARK,True)
    t(.945,.36,"72 systems per family",10,GREY,False,"right")
    t(.055,.304,"Family",10,GREY,True)
    t(.34,.304,"WA reference",10,BLUE,True,"center")
    t(.532,.304,"B + C",10,GREEN,True,"center")
    t(.796,.304,"Change in full passes",10,DARK,True,"center")
    b(.793,.094,.001,.185,RULE)
    for j,(g,k) in enumerate((("memory","Memory"),("rate","Rate"),("play","Play  ·  unseen"),("reversal","Reversal  ·  unseen"))):
        y=.256-.047*j;u,a=[int(s(g,k0)["joint"])for k0 in ("ref_wa","coarse")]
        t(.055,y,k,11,DARK,j>1)
        t(.34,y,str(u),12,BLUE,True,"center");t(.532,y,str(a),12,GREEN,True,"center")
        delta=a-u;length=abs(delta)*.013
        b(.794 if delta>0 else .793-length,y-.009,length,.018,GREEN if delta>0 else AMBER)
        t(.81+length if delta>0 else .775-length,y,f"{delta:+}",10.5,GREEN if delta>0 else AMBER,True,"left"if delta>0 else "right")
    t(.055,.047,"pp = percentage points. Paired intervals use resampling within each root. Development simulation only.",9.5,GREY)
    return fig
def information():
    fig,t,b=sheet(8.55,"SINGLE DRIVE   /   8,192 DEVELOPMENT SYSTEMS","Does a more informative command pay for itself?")
    t(.055,.818,"Angle RMS reduction with identical timing and control limits",13.2,DARK,True)
    t(.055,.773,"One dot per independent root, 1,024 systems each. Segment lengths are not comparable across columns.",10.5,GREY)
    b(.055,.459,.89,.001,RULE)
    for j,(term,name,maxv,minv,fmt) in enumerate((("replan","Anticipate the next decision",30.,0.,"+.2f"),("channel","Change the information channel",.5,-.3,"+.3f"))):
        a=.233+j*.40;width=.277
        t(a+width/2,.718,name,11,DARK,True,"center")
        X=lambda v:a+(v-minv)/(maxv-minv)*width
        b(X(0)-.00055,.247,.0011,.439,GREY)
        for v in ((0.,10.,20.,30.)if not j else(-.2,0.,.2,.4)):
            if v:b(X(v),.248,.0008,.433,RULE)
            t(X(v),.22,format(v,"g"),9.6,GREY,False,"center")
        data=sorted(read("yp_test_by_root",posterior="physics",term=term),key=lambda v:(v["role"]=="new",v["root"]))
        for h,r in enumerate(data):
            y=.660-h*.05-(.052 if h>=4 else 0)
            if not j:
                t(.055,y,r["root"],10.5,DARK,h>=4)
                t(.15,y,"new"if h>=4 else "earlier",9,GREEN if h>=4 else GREY)
            x=float(r["mrad"])*1000
            assert minv<=x<=maxv
            col=GREEN if x>=0. else AMBER
            b(min(X(0.),X(x)),y-.0016,abs(X(0.)-X(x)),.0032,col)
            fig.add_artist(plt.Circle((X(x),y),.0052,transform=fig.transFigure,color=col))
            t(a+width+.068,y,format(x,fmt),10,col,False,"right")
        q=get("yp_test_contrast",panel="pooled",group="primary",posterior="physics",effect=term)
        t(a+width/2,.181,"µrad",9.6,GREY,False,"center")
        lo,hi,mean=[float(q[s])*1000. for s in ("low975","high975","mrad")]
        t(a+width/2,.120,f"{mean:+.3f}   [{lo:+.3f}, {hi:+.3f}]",12.4,GREEN if lo>0. else DARK,True,"center")
    t(.055,.12,"Pooled, µrad",10,DARK,True)
    t(.055,.053,"Physical posterior at packet 5. Intervals use 97.5% stratified resampling. Positive values favor the change.",9.6,GREY)
    return fig
def transfer():
    fig,t,b=sheet(9.5,"SIX AXES    /    COMMON PROTOCOL    /    FIVE BATCHES","How often does the same controller pass every check?")
    v=lambda g,k:get("yt_full_controls",panel="aligned",group=g,method=k)
    u=lambda g:get("yt_full_comparisons",panel="aligned",group=g,method="coarse",reference="ref_wa",metric="joint")
    t(.055,.819,"A     Full passes under all 12 conditions",13.3,DARK,True)
    t(.055,.775,"The same frozen direction weight (3) is compared with WA. Parent-paired differences are in percentage points.",10,GREY)
    t(.055,.72,"Group",10,GREY,True);t(.255,.72,"Systems",10,GREY,True,"center")
    t(.351,.72,"WA",10,BLUE,True,"center");t(.444,.72,"B + C",10,GREEN,True,"center")
    t(.713,.72,"Difference with 95% interval",10,GREY,True,"center")
    samples=["all","fit_family","new_family","memory","rate","play","reversal"]
    labels=["All five batches","Seen drives","Unseen drives","Memory","Rate","Play","Reversal"]
    ls=[max(abs(float(u(k)[f]))for f in ("low","high"))for k in samples]
    end=max(10.,np.ceil(max(ls)*100./5.)*5.)
    bar=lambda j:.702+.163*(100.*j/end)
    for j in (-end,0,end):
        X=bar(j/100.)
        b(X,.342,.001,.351,RULE if j else GREY)
        t(X,.318,f"{j:+.0f}"if j else "0",9,GREY,False,"center")
    for j,(key,name)in enumerate(zip(samples,labels)):
        y=.672-.048*j-(.018 if j>=3 else 0.)
        a=v(key,"coarse");r=v(key,"ref_wa");m=u(key)
        t(.055,y,name,11,DARK,j<3);t(.255,y,a["n"],11,DARK,False,"center")
        t(.351,y,r["joint"],11.5,BLUE,True,"center");t(.444,y,a["joint"],11.5,GREEN,True,"center")
        lo,hi,point=[float(m[q])for q in ("low","high","delta")]
        color=GREEN if point>0 else AMBER
        b(bar(lo),y-.0018,bar(hi)-bar(lo),.0036,color)
        for z in (lo,hi):b(bar(z),y-.005,.001,.010,color)
        fig.add_artist(plt.Circle((bar(point),y),.005,transform=fig.transFigure,color=color))
        t(.945,y,f"{point*100:+.2f}",10.3,color,True,"right")
    b(.055,.285,.89,.0014,RULE)
    t(.055,.244,"B     Share of the gap between single-condition and full pass rates",13,DARK,True)
    q=get("yu_split_levels",group="all",stage="full",method="coarse")
    areas=np.array([float(q[s])for s in ("future","observer","density")]);ratios=areas/areas.sum()
    start=.055
    for a,c in zip(ratios,(GREEN,BLUE,AMBER)):
        b(start,.167,.89*a,.032,c);start+=.89*a
    for x,r,tag0,col in zip((.055,.41,.72),ratios,("Future measurement","Observer history","Integration"),(GREEN,BLUE,AMBER)):
        t(x,.132,f"{tag0}   {100*r:.1f}%",10.7,col,True)
    t(.055,.080,"The gap is averaged across the six possible orders of enforcing the factors. A share describes the scoring rule.",9.6,GREY)
    t(.055,.046,"Retrospective development summary. The tuning panel and the panel with separately rebuilt prefixes are excluded.",9.6,GREY)
    return fig
def timecases():
    fig,t,b=sheet(8.1,"LIVE SOFTWARE CLOCK    /    D57","From a received packet to a usable correction")
    t(.055,.814,"Actual plan acceptance at the 275 ms decision point",13,DARK,True)
    t(.055,.76,"Lower loop period 50 ms. Each row is measured in complete simulated episodes with causal feedback.",10.5,GREY)
    names={"Q":{"previous":"WA reference","coarse":"Direction metric","hybrid":"Physical packet and peaks"},
           "K":{"coarse":"Direction metric","none":"New packets masked","three":"Three new packets"}}
    t(.055,.693,"Measured controller",10,GREY,True)
    t(.512,.693,"Plans accepted / total",10,GREY,True,"center")
    t(.788,.693,"p95 (ms)",10,GREY,True,"center")
    t(.94,.693,"Late ticks",10,GREY,True,"right")
    for j,(g,mapping)in enumerate(names.items()):
        a=.638-.28*j
        t(.055,a,"451 AND 452    ·    64 SYSTEMS"if g=="Q"else"445    ·    32 SYSTEMS",9.5,BLUE,True)
        for l,(k,name)in enumerate(mapping.items()):
            r=get("ym_actual_systems",panel=g,method=k);y=a-.061*(l+1)
            n=int(r["n"]);v=int(r["ready"]);f=int(r["failures"])
            t(.055,y,name,11,DARK,l==1)
            b(.361,y-.013,.238,.026,RULE);b(.361,y-.013,.238*v/n,.026,GREEN)
            t(.61,y,f"{v} / {n}",10.8,GREEN,True)
            p=float(r["plan95"])
            t(.788,y,f"{p:.1f}",11,AMBER if p>275 else DARK,True,"center")
            t(.94,y,str(f),11,AMBER if f else DARK,False,"right")
        b(.055,a-.222,.89,.0014,RULE)
    t(.055,.089,"A missed plan leaves the original controller in place. A late tick is a separate lower-loop event.",10,GREY)
    t(.055,.045,"One history and one physical replay per test. No results here qualify a hardware bus or a physical motor.",9.6,GREY)
    return fig
def repeat():
    fig,t,b=sheet(8.35,"SIX AXES    /    453    /    STRESS TEST","Does an improvement survive fresh sensor noise?")
    t(.055,.811,"Same plan, ten independently generated measurement suffixes",13,DARK,True)
    t(.055,.763,"Each suffix must pass three observation histories and two integration densities. A system counts only once.",10.4,GREY)
    ax=fig.add_axes([.106,.264,.566,.416])
    top=0.;series=[]
    for name,label,col,marker in (("wa","WA reference",GREY,"s"),("coarse","Direction metric",BLUE,"o"),
                 ("expanded","More scenarios","#6956a4","v"),("shifted","Shifted operating point",GREEN,"D"),
                 ("small","Shorter shifted action",AMBER,"^")):
        v=read("yv_full_curve",group="all",method=name)
        y=[float(q["expected"])for q in v];x=[int(q["required"])for q in v]
        assert x==list(range(1,11))
        ax.plot(x,y,color=col,lw=2.1,marker=marker,markersize=4.8,label=label)
        top=max(top,max(y));series.append((label,col,y))
    ax.set_xticks(range(1,11));ax.set_xlim(.8,10.2);ax.set_ylim(0,np.ceil(top/5.)*5+2)
    ax.spines[["top","right","left"]].set_visible(False);ax.spines["bottom"].set_color(RULE)
    ax.grid(axis="y",color=RULE);ax.tick_params(length=0,pad=6)
    ax.set_xlabel("Number of required measurement suffixes",labelpad=10)
    ax.set_ylabel("Expected full passes / 144",labelpad=10)
    t(.716,.682,"Method",10,GREY,True);t(.945,.682,"10 / 10",10,GREY,True,"right")
    for j,(name,col,y)in enumerate(series):
        v=.619-.073*j
        t(.715,v,name,10.1,col,True);t(.945,v,f"{y[-1]:.0f}",11,col,True,"right")
    t(.055,.128,"Each point averages all subsets of the stated size. The rightmost point is the observed intersection of 60 conditions.",9.5,GREY)
    t(.055,.076,"The curves use the same 144 development systems. Extra draws measure repeatability and do not increase the sample size.",9.5,GREY)
    return fig
def run(mode,action):
    assert mode in ("factorial","repeat","transfer","timecases","information")
    figure=globals()[mode]()
    if action=="write":
        b=BytesIO()
        figure.savefig(b,format="svg",metadata={"Date":None,"Title":"ActuatorScope R39 "+mode})
        with (ROOT/("yz_"+mode+".svg")).open("xb")as f:f.write(b"".join(x.rstrip()+b"\n"for x in b.getvalue().splitlines()))
    elif action=="preview":
        b=BytesIO();figure.savefig(b,format="png",dpi=80)
        print(base64.b64encode(b.getvalue()).decode("ascii"))
    else:raise ValueError(action)
if __name__=="__main__":run(*sys.argv[1:])
