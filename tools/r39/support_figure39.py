"""Draw the support diagnostic from the public aggregate CSV. No plotting dependencies."""
from pathlib import Path
import argparse
import csv
from html import escape


def plot(folder,out):
    with (folder/"support_geometry.csv").open() as f:
        rows=[r for r in csv.DictReader(f) if r["stage"].startswith(("t0","t1"))]
    assert len(rows)==52
    W,H=1080,690
    blue="#115c87"
    rust="#b3471f"
    grey="#40546b"
    ink="#112d43"
    svg=[f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" role="img">',
         '<title>Franka Panda: load transmission across a lift</title>',
         '<desc>Nominal height and torque slope aligned with a vertical point load. The slope appears at lift and falls at return.</desc>',
         '<rect width="100%" height="100%" fill="#ffffff"/>',
         '<g font-family="DejaVu Sans,Arial,sans-serif">']
    def text(x,y,t,size=16,c=ink,bold=False,align="start"):
        svg.append(f'<text x="{x}" y="{y}" text-anchor="{align}" font-size="{size}" fill="{c}" font-weight="{700 if bold else 400}">{escape(str(t))}</text>')
    def line(a,b,c,d,color,width=1):
        svg.append(f'<path d="M{a},{b} L{c},{d}" stroke="{color}" stroke-width="{width}"/>')
    def x(t):
        return 92+t*69
    def pts(k,fun,rev=False):
        src=rows[::-1] if rev else rows
        return " ".join(f'{x(int(r["stage"][1:])/1000):.2f},{fun(float(r[k])):.2f}' for r in src)
    def curve(k,fun,c):
        svg.append(f'<polyline fill="none" stroke="{c}" stroke-linejoin="round" stroke-width="3.2" points="{pts(k,fun)}"/>')
    text(42,39,"When does nominal payload become visible in joint torque?",25,ink,True)
    text(43,69,"Franka Panda   /   30 development records   /   5 mass levels   /   nominal hand offset 100 mm",16,grey)
    text(44,111,"Nominal height above model base (m)",17,blue,True)
    amp=[float(r[k])for r in rows for k in ("lo","hi","alpha_dynamic")]
    bot=min(-.75,min(amp)-.05)
    high=max(1.5,max(amp)+.05)
    y=lambda h:284-350*h
    z=lambda h:569-216*(h-bot)/(high-bot)
    for a,b,label in ((2.5,3.5,"Low"),(7.,7.6,"High"),(12.75,13.75,"Return")):
        svg.append(f'<rect x="{x(a)}" y="123" width="{x(b)-x(a)}" height="447" fill="#fbf0d5"/>')
        text((x(a)+x(b))/2,112,label,14,"#835722",True,"middle")
    for s in (0,.2,.4):
        line(x(0),y(s),x(14),y(s),"#d6dfe7")
        text(78,y(s)+5,s,15,grey,align="end")
    curve("z_med_m",y,blue)
    text(44,329,"Across-mass response relative to nominal gravity",17,ink,True)
    line(610,324,640,324,blue,3)
    text(649,329,"Static",15)
    line(721,324,751,324,rust,3)
    text(758,329,"Dynamic",15)
    for s in (-.5,0,.5,1,1.5):
        if not bot<=s<=high:continue
        line(x(0),z(s),x(14),z(s),"#92a3b2" if s in (0,1) else "#d6dfe7")
        text(78,z(s)+5,s,15,grey,align="end")
    svg.append(f'<polygon fill="#85b4d2" fill-opacity=".33" points="{pts("hi",z)} {pts("lo",z,True)}"/>')
    curve("alpha",z,blue)
    curve("alpha_dynamic",z,rust)
    for t in range(15):
        text(x(t),595,t,15,grey,align="middle")
    text(580,621,"Recording time (s)",16,align="middle")
    text(43,650,"Shading: 95% file bootstrap for the static slope. Gold bands: original diagnostic windows.",15,grey)
    text(43,673,"Slopes are group statistics. They are not measurements of support fraction or contact state.",15,grey)
    svg.append("</g></svg>")
    with out.open("x") as f:
        f.write("\n".join(svg)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    plot(a.folder,a.out)
