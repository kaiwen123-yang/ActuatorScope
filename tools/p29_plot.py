"""Plot relative improvements on extra roots. Reads published aggregates only."""
import argparse,csv
from xml.etree import ElementTree as ET
from p26_score import RES


def figure():
    with (RES/"p29_recheck_summary.csv").open() as f:
        rows={(r["panel"],r["model"]):r for r in csv.DictReader(f)}
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="1160" height="504" viewBox="0 0 1160 504" role="img">',
         '<title>P29 追加常规仿真复核，逐世界计价与联合训练对两种误差的影响</title>',
         '<rect width="1160" height="504" fill="#f8fafc"/>',
         '<g font-family="Noto Sans CJK SC,Microsoft YaHei,PingFang SC,Arial,sans-serif" fill="#183146">']
    def label(x,y,t,size=16,weight=400,color="#183146",anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" font-weight="{weight}" fill="{color}">{t}</text>')
    def line(x1,y1,x2,y2):
        out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="#c9d6df" stroke-width="1"/>')
    label(38,43,"P29    |    逐世界计价与联合训练分别改善了什么",26,700)
    label(38,76,"四批新仿真，每批 256 个父样本。正值为改善，负值为退步。各列横轴刻度不同。",16,400,"#45627a")
    out.append('<rect x="24" y="103" width="1112" height="330" rx="12" fill="white"/>')
    label(43,144,"开发根",17,600)
    titles=[("选案遗憾","P28 逐世界计价 vs 先平均",12.),("动作差误差","P29 联合 vs 同损失投票",1.),("选案遗憾","P29 联合 vs 同损失投票",3.)]
    for j,(head,subtitle,span) in enumerate(titles):
        center=325+313*j
        label(center,135,head,18,700,anchor="middle")
        label(center,162,subtitle,14,400,"#466376","middle")
        label(center,187,f"±{span:g}%",13,400,"#718497","middle")
    out.append('<rect x="27" y="376" width="1106" height="50" rx="6" fill="#eaf0f5"/>')
    for j in range(3):line(325+j*313,194,325+j*313,421)
    line(39,194,1119,194)
    for i,k in enumerate(["fresh1","fresh2","fresh3","fresh4","all"]):
        def v(name,column):return float(rows[k,name][column])
        p=[1-v("pairvote","cost")/v("pairvote","mean"),1-v("control","dq")/v("vote_value","dq"),
           1-v("control","cost")/v("vote_value","cost")]
        y=218+i*45
        label(43,y+6,str(29122105+i) if i<4 else "合并",16,700 if i==4 else 400)
        for j,ratio in enumerate(p):
            a=100.*ratio
            assert abs(a)<titles[j][2]
            width=a/titles[j][2]*84.
            center=325+j*313
            color="#00776a" if a>0 else "#b04422"
            out.append(f'<rect x="{center+min(0,width):.2f}" y="{y-9}" width="{abs(width):.2f}" height="18" rx="3" fill="{color}"/>')
            label(round(center+width+(6 if a>0 else -6)),y+6,f"{a:+.2f}%",15,700,color,"start" if a>0 else "end")
    label(38,470,"相对改善 = 1 − 新方法误差 / 对照误差。合并行先对样本取均值再计算比例。P29 两种模型均逐世界计价。",15,400,"#45627a")
    out.append("</g></svg>")
    body="\n".join(out)+"\n"
    ET.fromstring(body)
    return body


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--write",action="store_true")
    a=p.parse_args();f=RES/"p29_recheck.svg"
    if a.write:f.write_text(figure(),encoding="utf8")
    assert f.read_text(encoding="utf8")==figure()
    print("PASS plot regenerated")
