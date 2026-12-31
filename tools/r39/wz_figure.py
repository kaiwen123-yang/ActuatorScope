"""Make a denominator-aware figure from the two frozen public control tables.
The only file-writing mode creates an absent SVG. The default emits a PNG preview to stdout."""
from pathlib import Path
from io import BytesIO
import csv,sys,base64
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
ROOT=Path(__file__).resolve().parents[2]/"experiments"/"r39"
def rows(name):
    with (ROOT/(name+".csv")).open(encoding="utf8",newline="")as f:return list(csv.DictReader(f))
def make():
    a={v["method"]:v for v in rows("wl_new_control")if v["root"]=="all" and v["group"]=="primary"}
    b={v["method"]:v for v in rows("wk_combined_results")if v["group"]=="all"}
    dark="#172d40";teal="#00796d";oxide="#be4e22";muted="#52697b";blue="#2a67aa";thin="#e2e9ee"
    plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"svg.fonttype":"none","svg.hashsalt":"ActuatorScope-R39",
                         "axes.unicode_minus":True,"text.color":dark})
    fig=plt.figure(figsize=(11.6,9.2),facecolor="white")
    def txt(x,y,t,sz=11,c=dark,align="left",bold=False):
        fig.text(x,y,t,ha=align,va="center",fontsize=sz,color=c,fontweight="bold"if bold else"normal")
    def line(y):
        fig.add_artist(Rectangle((.048,y),.904,.0015,transform=fig.transFigure,color=thin,lw=0))
    txt(.048,.96,"ACTUATORSCOPE     /     R39     /     DEVELOPMENT SIMULATION",10,teal,bold=True)
    txt(.048,.912,"How often did control improve under every tested condition?",18,bold=True)
    line(.875)
    txt(.048,.838,"1     Single actuator    ·    2,048 apparatuses",14,bold=True)
    txt(.048,.799,"24 unknown settings × 8 noise draws. A pass requires better tracking and no increase in drive RMS or peak.",10,muted)
    l=.285;w=.372
    for x,t in ((.723,"Passed"),(.825,"Worse"),(.949,"Gain (mrad)")):txt(x,.753,t,10,muted,"right",True)
    txt(l,.753,"Share of apparatuses",10,muted,bold=True)
    def bar(x,y,size,color):
        fig.add_artist(Rectangle((x,y-.012),size,.024,transform=fig.transFigure,facecolor=color,lw=0))
    for j,(k,title)in enumerate((("original_A","Initial 27-point screen"),("fallback_A","Expanded, fallback only"),
                       ("replan_A","Expanded, replan"),("update_A","Replan + stop update"))):
        v=a[k];n=int(v["n"]);success=int(v["joint"]);worse=n-int(v["within"])
        assert n==2048 and int(v["settings"])*int(v["repeats"])==192
        pos=.706-j*.05
        txt(.048,pos,title,10.5,bold=j==2)
        bar(l,pos,w,thin);bar(l,pos,w*success/n,teal);bar(l+w*(1.-worse/n),pos,w*worse/n,oxide)
        txt(.723,pos,f"{success:,}",11,teal,"right",True)
        txt(.825,pos,str(worse),11,oxide,"right",True)
        txt(.949,pos,f"{float(v['gain_mrad']):.3f}",11,dark,"right")
    for x,c,label in ((.048,teal,"Passed all 192"),(.266,thin,"Within limits, no strict gain"),(.632,oxide,"Worse in at least one condition")):
        bar(x,.501,.014,c);txt(x+.023,.501,label,9.5,muted)
    line(.465)
    txt(.048,.424,"2     Six-axis contact    ·    432 systems",14,bold=True)
    txt(.048,.386,"3 history models × 2 integration settings per noise draw. All 24 motor constraints are checked individually.",10,muted)
    l=.277;w=.347
    for x,t,c in ((.695,"First 12",blue),(.804,"All 60",teal),(.949,"Burden >5%",oxide)):
        txt(x,.341,t,10,c,"right",True)
    txt(l,.341,"Systems passing every condition",10,muted,bold=True)
    for j,(k,title)in enumerate((("wide","Wide basis"),("original","Original 60-D"),("short","Scaled to 0.36"),("field","Joint scenarios, 0.65"))):
        q=b[k];first=int(q["nominal"]);all1=int(q["all10"]);rise=int(q["high8"])
        assert int(q["n"])==432 and 0<=all1<=first<=60
        y=.294-j*.051
        txt(.048,y,title,10.5,bold=j==3)
        bar(l,y,w,thin);bar(l,y,w*first/60,blue);bar(l,y,w*all1/60,teal)
        for x,t,c in ((.695,first,blue),(.804,all1,teal),(.949,rise,oxide)):
            txt(x,y,str(t),11,c,"right",True)
    for i in (0,15,30,45,60):txt(l+w*i/60,.103,str(i),9,muted,"center")
    txt(.048,.062,"Gain in panel 1 is mean angular RMS reduction. In panel 2, green marks the subset passing all 60 conditions.",9.4,muted)
    txt(.048,.034,"Burden counts systems with an increase above 5% on any of the eight additional draws. Conditions share systems.",9.4,muted)
    return fig
if __name__=="__main__":
    figure=make()
    if sys.argv[1:]==["write"]:
        p=ROOT/"wz_panels.svg"
        with p.open("xb")as f:figure.savefig(f,format="svg",metadata={"Date":None,"Title":"ActuatorScope strict control comparisons"})
        path=ROOT/"wz_panels.svg"
        path.write_bytes(b"".join(row.rstrip()+b"\n"for row in path.read_bytes().splitlines()))
    else:
        assert not sys.argv[1:]
        out=BytesIO();figure.savefig(out,format="png",dpi=88)
        print(base64.b64encode(out.getvalue()).decode("ascii"))
