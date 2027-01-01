"""Figures use only signed public tables. Regenerate separately from the original files."""
from yz_figure import sheet,get,read,DARK,GREEN,BLUE,AMBER,GREY,LIGHT,RULE,ROOT,BytesIO,base64,sys,np
def causes():
    fig,t,b=sheet(9.1,"B   /   PAIRED REPLAYS   /   461","Why were 775 increases missed?")
    t(.055,.811,"833 changed actions     ·     775 actual increases     ·     58 clear cases",13,DARK,True)
    t(.055,.765,"The physical evaluation kernel is held fixed. Each row substitutes the indicated part of the predicted motor command.",10.3,GREY)
    for x,label in ((.055,"Source of replacement"),(.405,"Fraction of increases flagged"),(.787,"Missed"),(.918,"False alerts")):
        t(x,.696,label,10,GREY,True,"left"if x<.7 else "center")
    for j,(k,label) in enumerate((("original","Original surrogate"),("level","Old-plan command"),("change","Change in command"),("both","Both components"))):
        y=.630-.122*j;t(.055,y,label,11.5,DARK,True)
        for i,kind in enumerate(("truth","virtual")):
            tick=y+.016-.043*i
            if k=="original"and i:continue
            if i:q=get("us_wire_swap",group="all",method="native_"+k)
            else:q=get("ua_old_effects",group="all",version=("true_"+k)if k!="original"else k)
            count=int(q["correct"]);den=count+int(q["miss"]);col=GREEN if i else BLUE
            if not j:col=AMBER
            b(.405,tick-.009,.245,.018,"#edf2f6")
            b(.405,tick-.009,.245*count/den,.018,col)
            t(.706,tick,f"{100*count/den:.1f}%",10.3,col,True,"right")
            t(.787,tick,q["miss"],11,DARK,True,"center")
            t(.918,tick,q["false_alarm"],11,DARK,False,"center")
        b(.055,y-.068,.89,.001,RULE)
    b(.055,.146,.016,.014,BLUE);t(.080,.153,"Actual future commands supplied for diagnosis only",10,BLUE,True)
    b(.56,.146,.016,.014,GREEN);t(.586,.153,"Real control law on an estimated motor",10,GREEN,True)
    t(.055,.093,"An alert may identify the wrong axis. With the true old-plan command, 717 pairs trigger an alert and 643 identify a correct channel.",9.2,GREY)
    t(.055,.051,"Any increase above the original tolerance counts. The 5% tail is evaluated separately. All cases are development simulations.",9.4,GREY)
    return fig
def controls():
    fig,t,b=sheet(9.25,"C   /   288 NEW SYSTEMS   /   UNSEEN DRIVES","Does better force tracking survive the motor checks?")
    t(.055,.813,"All 12 conditions must pass. Counts refer to independent systems within each panel.",12,DARK,True)
    for x,s in ((.055,"Policy"),(.47,"Mean slide-force improvement"),(.730,"Task"),(.820,"Full"),(.918,">5%")):
        t(x,.742,s,10,GREY,True,"left"if x<.1 else"center")
    groups=(("ue","475   •   Change the reference trajectory",(("coarse","Original direction"),("late","One plan"),("rolling","Earlier rolling solver"),("old_only","Old plan as reference"),("dual","Both references"))),
         ("uj","476   •   Update the synchronized motor command",(("coarse","Original direction"),("double","Both references"),("tiny","Reduced initial step"),("small_double","Reduced + both references"))))
    pos=.688
    for file,header,arms in groups:
        b(.05,pos-.021,.90,.043,"#e9f1f4");t(.058,pos,header,11,DARK,True);t(.940,pos,"144 systems",10,GREY,True,"right");pos-=.063
        for key,lab in arms:
            v=get(file+"_test_scores",method=key,group="all");gain=float(v["slide_mN"])
            c=GREY if key=="coarse"else GREEN
            t(.055,pos,lab,10.6,DARK,key=="coarse")
            b(.341,pos-.010,.248,.020,"#eef3f6");b(.341,pos-.010,gain*.248/3,.020,c)
            t(.67,pos,f"{gain:.3f} mN",9.5,c,True,"right")
            for x,k,color in ((.730,"task",DARK),(.820,"joint",BLUE),(.918,"high",AMBER)):t(x,pos,v[k],11,color,True,"center")
            pos-=.049
        pos-=.017
    t(.055,.095,"Even with hindsight, the 17,632 tested 475 candidates give only 5 full passes. The original direction has a different first action.",9.5,GREY)
    t(.055,.049,"Higher is better except in the last column, which counts any motor cost rising more than 5% from natural hold.",9.5,GREY)
    return fig
def trade():
    fig,t,b=sheet(8.8,"B   /   UNSEEN DRIVES   /   MATCHED COVERAGE","Did training on rejected actions reduce risk?")
    t(.055,.811,"817 selected actions, ranked by the estimated risk of a large increase",12.5,DARK,True)
    t(.055,.760,"The same number of rows is admitted at each point. Percentages are conditional on admission. Lower is better.",10.2,GREY)
    methods=(("selected","Selected only",AMBER,"o"),("complete","Selected + all rejected",BLUE,"D"),("native","Native controller in simulation",GREEN,"s"))
    for i,(field,title)in enumerate((("raised","Any increase"),("high","Increase above 5%"))):
        ax=fig.add_axes([.095+i*.478,.268,.35,.37]);t(.095+i*.478,.69,title,12.2,DARK,True)
        for k,label,c,marker in methods:
            q=read("uk_test_accept",role="selected",panel="both",method=k)
            y=[100.*int(v[field])/int(v["accepted"])for v in q]
            ax.plot([int(v["accepted"])for v in q],y,lw=2.2,color=c,marker=marker,markersize=5)
        ax.spines[["left","top","right"]].set_visible(False);ax.grid(axis="y",color=RULE)
        ax.set_xticks([81,204,408,612,817]);ax.set_ylabel("Admitted actions with an increase (%)",fontsize=9)
        ax.set_xlabel("Number of actions admitted",fontsize=9.5,labelpad=8);ax.tick_params(length=0,pad=5)
    for j,(k,label,c,_)in enumerate(methods):
        x=.095+.264*j;b(x,.132,.018,.008,c);t(x+.027,.136,label,9.8,c,True)
    t(.055,.062,"Ranking over a known panel is diagnostic. The separate policy test uses thresholds set on training systems.",9.5,GREY)
    return fig
if __name__=="__main__":
    name,mode=sys.argv[1:];fig={"causes":causes,"controls":controls,"trade":trade}[name]()
    q=BytesIO()
    if mode=="preview":
        fig.savefig(q,format="png",dpi=74);print(base64.b64encode(q.getvalue()).decode())
    elif mode=="write":
        fig.savefig(q,format="svg",metadata={"Date":None,"Title":"ActuatorScope U "+name})
        with (ROOT/("uz_"+name+".svg")).open("xb")as h:h.write(b"".join(x.rstrip()+b"\n"for x in q.getvalue().splitlines()))
    else:raise ValueError(mode)
