"""D57 plots from verified tables. No pre-selected successes or new labels."""
from yz_figure import sheet,read,get,DARK,GREEN,BLUE,AMBER,LIGHT,GREY,RULE,ROOT,BytesIO,base64,sys,np
def control():
    fig,t,b=sheet(9.8,"CLOSED LOOP   /   THREE PANELS","Force tracking improves. Joint constraints still bind.")
    t(.055,.810,"Mean slide-force RMS reduction and strict system counts",13,DARK,True)
    t(.055,.770,"The bars share one scale across panels. Every full pass satisfies task and electrical / shaft limits in all 12 conditions.",10.1,GREY)
    for x,label,align in ((.055,"Controller","left"),(.324,"0","left"),(.469,"2 mN","center"),(.614,"4 mN","right"),(.722,"Task","center"),(.817,"Full","center"),(.928,">5%","center")):
        t(x,.714,label,10,GREY,True,align)
    panels=(("ve","461   •   Early intervention and feedback",(("coarse","Original direction"),("late","One decision"),("rolling","Two decisions"),("combined","Early + two updates"))),
            ("vi","463   •   Bounded changes on the original feedback",(("coarse","Original direction"),("once","First update only"),("guarded","Both updates"))),
            ("vn","464   •   Unseen transmissions only",(("coarse","Original direction"),("tail","Tail update only"),("strict","Strict second check"),("tiny","Original × 0.36"))))
    y=.668
    for name,title,items in panels:
        b(.05,y-.019,.91,.038,"#edf3f6");t(.055,y,title,10.7,DARK,True);t(.943,y,"144 systems",9.7,GREY,True,"right")
        y-=.046
        for k,label in items:
            q=get(name+"_test_scores",group="all",method=k)
            v=float(q["slide_mN"]);col=GREY if k=="coarse"else GREEN
            t(.055,y,label,10.5,DARK,k=="coarse")
            b(.324,y-.007,.290,.014,"#edf3f6");b(.324,y-.007,.290*v/4,.014,col)
            t(.665,y,f"{v:.3f}",10,col,True,"right")
            for x,field,color in ((.722,"task",DARK),(.817,"joint",BLUE),(.928,"over5"if name=="ve"else"high",AMBER)):
                t(x,y,q[field],11,color,True,"center")
            y-=.041
        y-=.016
    t(.055,.057,"Higher is better for force reduction and passes. The right column counts systems with any motor cost increase above 5%.",9.7,GREY)
    t(.055,.025,"The groups use different systems. Compare policies within a group. All panels are development simulations.",9.7,GREY)
    return fig
def timing():
    fig,t,b=sheet(8.2,"D57   /   32 SYSTEMS   /   SOFTWARE CLOCK","Which plans actually reached the controller?")
    t(.055,.809,"Each dot shows one planning call. The vertical line is the 275 ms reception limit.",12,DARK,True)
    ax=fig.add_axes([.30,.211,.532,.505])
    y=0
    for j,(k,label) in enumerate((("vg","Shared process"),("vk","Separate worker"),("vl","Short first solve"))):
        for h in (1,24,32):
            rows=read(k+"_test_decisions",tick=h)
            assert len(rows)==32
            a=np.array([float(p["plan_ms"])for p in rows])
            ok=np.array([int(p["ready"])for p in rows],bool)
            offset=np.random.default_rng(55+y).uniform(-.18,.18,len(a))
            ax.scatter(a,offset+y,s=18,alpha=.74,c=np.where(ok,GREEN,AMBER),linewidths=0)
            ax.text(-6,y,"k = "+str(h),va="center",ha="right",fontsize=10,color=GREY)
            if h==24:ax.text(-233,y,label,va="center",weight="bold",color=DARK,fontsize=10.8)
            ax.text(757,y,f"{int(ok.sum())} / 32",va="center",ha="center",fontsize=11.5,weight="bold",color=GREEN if ok.sum()==32 else AMBER)
            y+=1
        if j<2:ax.axhline(y-.5,color=RULE,lw=.9)
    ax.set_xlim(0,675);ax.set_ylim(8.5,-.5);ax.set_yticks([]);ax.set_xticks(np.arange(0,601,100))
    for name in ("left","right","top"):ax.spines[name].set_visible(False)
    ax.spines["bottom"].set_color(RULE);ax.tick_params(length=0,pad=5);ax.grid(axis="x",color=RULE,lw=.8);ax.set_axisbelow(True)
    ax.set_xlabel("Plan latency from the scheduled packet (ms)",labelpad=9)
    ax.axvline(275,color=DARK,ls="--",lw=1.3)
    t(.055,.747,"Scheduler",10,GREY,True);t(.886,.747,"Accepted",10,GREY,True,"center")
    t(.45,.747,"Accepted",10,GREEN,True);t(.598,.747,"Missed",10,AMBER,True)
    t(.055,.084,"Low-level misses across 2,048 ticks per run: 275, 0 and 0. A plan also needs timely retrieval and a valid prior history.",9.8,GREY)
    t(.055,.045,"One history and one replay per system. The final schedule uses one finite update at k = 1 and two at k = 24 and 32.",9.8,GREY)
    return fig
if __name__=="__main__":
    name,mode=sys.argv[1:];fig={"control":control,"timing":timing}[name]()
    q=BytesIO()
    if mode=="preview":
        fig.savefig(q,format="png",dpi=82);print(base64.b64encode(q.getvalue()).decode())
    elif mode=="write":
        fig.savefig(q,format="svg",metadata={"Date":None,"Title":"ActuatorScope V "+name})
        with (ROOT/("vz_"+name+".svg")).open("xb")as h:h.write(b"".join(x.rstrip()+b"\n"for x in q.getvalue().splitlines()))
    else:raise ValueError(mode)
