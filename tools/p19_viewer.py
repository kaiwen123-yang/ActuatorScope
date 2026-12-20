"""Offline comparison of the measured numerical outputs of p19_order_probe.m."""
import argparse
import csv
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
PAGE=ROOT/"docs/P19单电机模型阶次对照.html"


def read(name,cols):
    with (ROOT/f"results/p19_{name}.csv").open(encoding="utf8",newline="") as f:
        return [[r[c] if c=="model" else round(float(r[c]),10) for c in cols]
                for r in csv.DictReader(f)]


def render():
    points=read("frequency","model JL_kgm2 hz dq_pct dtau_nm q_phase_delta_deg tau_nm".split())
    current=read("current",["hz","delta_pct"])
    order=["rigid","three10","three30"]
    assert len(points)==192 and len(current)==16
    filtered=[row for row in points if row[0] in order]
    assert len({tuple(p[:3]) for p in filtered})==144
    data=json.dumps([filtered,current],allow_nan=False,separators=(",",":"))
    return HTML.replace("__POINTS__",data).encode()


HTML="""<!doctype html><html lang="zh-CN"><meta charset="UTF-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>单电机模型阶次对照 · ActuatorScope</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#eef3f3;color:#132e39;font:15px/1.6 system-ui,'Microsoft YaHei',sans-serif;font-variant-numeric:tabular-nums}
main{max-width:1030px;margin:auto;padding:30px 25px}header{display:flex;justify-content:space-between;gap:5px;flex-wrap:wrap;font-weight:650;letter-spacing:.035em;color:#0b6b61}
h1{font-size:clamp(24px,4vw,36px);line-height:1.26;margin:18px 0 10px}h2{font-size:17px;margin:0 0 10px}
p{margin:7px 0 14px;color:#405e6b}section{background:white;border:1px solid #d7e3e4;border-radius:13px;padding:20px;margin:13px 0}
.line,.legend{display:flex;align-items:center;gap:8px 18px;flex-wrap:wrap}.line{justify-content:space-between}
select,button{padding:7px 9px;color:inherit;background:#fff;border:1px solid #bfd1d2;border-radius:6px;font:inherit;cursor:pointer}button[aria-pressed=true]{background:#17465b;color:white}
.metric{display:grid;grid-template-columns:repeat(4,1fr);gap:10px;margin-top:14px}.metric div{background:#fff;border-radius:10px;padding:12px 15px;border-top:3px solid}
strong{display:block;font-size:clamp(21px,3.1vw,29px)}small,.note{font-size:13px;color:#4b6470}
svg{width:100%;display:block;overflow:visible}svg text{font:12px system-ui;fill:#476372}
#hz{width:100%;accent-color:#19716c}#readout{font-weight:700}
table{font-size:14px;border-collapse:collapse;text-align:right;width:100%}td,th{padding:8px 6px;border-bottom:1px solid #e0eaec}td:first-child,th:first-child{text-align:left}th{font-weight:500;color:#455d68}
.legend label{cursor:pointer;font-size:13px}.legend input{vertical-align:middle}
@media(max-width:680px){main{padding:19px 11px}section{padding:13px}.metric{grid-template-columns:1fr 1fr;gap:7px}.metric div{padding:9px 10px}.legend{gap:4px 10px}td,th{padding:7px 2px}table{font-size:12px}.hide{display:none}}
</style>
<main><header>ACTUATORSCOPE / P19 <span>离线单轴仿真 · 无硬件连接</span></header>
<h1>双惯量要在什么频段复查？</h1>
<p>保持总惯量不变，以双惯量为比较基准。切换负载、移动频率滑块，查看合并成刚体或拆出中间惯量后，负载响应改变多少。</p>
<div class="line"><label>负载惯量　<select id="load"><option value="0.0033">0.0033 kg·m²</option><option selected value="0.006">0.0060 kg·m²</option><option value="0.0087">0.0087 kg·m²</option></select></label>
<div><button data-i="2">10 Hz</button> <button data-i="7">75 Hz</button> <button data-i="12">210 Hz</button></div></div>
<div id="metrics" class="metric"></div>
<section><div class="line"><h2>机械响应的相对复偏差</h2><span id="readout"></span></div>
<div class="legend" id="legend"></div>
<svg id="plot" role="img" aria-label="单惯量和两种三惯量相对双惯量的频率响应差"></svg>
<input id="hz" type="range" min="0" max="15" step="1" value="7" aria-label="频率采样点">
<small>横纵坐标均为对数刻度。点为 MATLAB 计算的 16 个频点，连线仅引导阅读。滑块按采样点顺序切换。</small>
<table><thead><tr><th>机械模型</th><th>轴矩幅值<br>N·m</th><th>轴矩复差<br>N·m</th><th class="hide">相位差<br>度</th><th>复偏差<br>%</th></tr></thead><tbody id="detail"></tbody></table>
<p class="note">单位正弦转矩输入。相对复偏差为两复响应之差的模除以双惯量响应的模，反映幅值与相位。无外载时轴矩与负载角的相对复偏差相同。高频分母小，需同时查看绝对复差。</p></section>
<section><h2>这些曲线怎样用于选模型</h2>
<p>单惯量合并转子和负载。双惯量保留中间的刚度、阻尼。三惯量分别从驱动侧拆出 10% 或 30% 作为中间级，匹配总惯量、静态柔度和低频等效阻尼。电流环另作一阶 210 Hz 与双极点 420 Hz 对照，不叠加到机械曲线上。</p>
<p>此处是已啮合的线性模型，不含间隙切换、驱动限幅和摩擦记忆。曲线给出模型敏感性，不能当成电机实测误差、共振峰或上机允许频率。若跨负载实测仍出现未解释的第二个扭转特征，再考虑第三惯量。</p></section>
<small>来源　P19 · p19_order_probe.m　/　p19_frequency.csv　/　p19_current.csv</small>
</main><script>
const [raw,current]=__POINTS__, by=k=>document.getElementById(k),
ids=['rigid','three10','three30'], labels=['刚性单惯量','三惯量 10%','三惯量 30%','电流环对照'],
colors=['#9b4b24','#096e66','#315ca3','#685392'],hz=by('hz'),load=by('load'),freq=current.map(d=>d[0]);
by('legend').innerHTML=ids.map((k,i)=>'<label style="color:'+colors[i]+'"><input type="checkbox" checked> '+labels[i]+'</label>').join('');
const flags=[...document.querySelectorAll('#legend input')],btns=[...document.querySelectorAll('button')];
const fmt=v=>v.toFixed(v<1?3:2);
function update(){
 const sel=+hz.value,f=freq[sel],cur=ids.map(k=>raw.filter(d=>d[0]===k&&d[1]===+load.value));
 const vals=cur.map(a=>a[sel]); if(vals.some(d=>d[2]!==f))throw Error('frequency');
 const numbers=vals.map(d=>d[3]).concat(current[sel][1]);
 by('metrics').innerHTML=numbers.map((v,j)=>'<div style="color:'+colors[j]+'">'+labels[j]+'<strong>'+fmt(v)+'%</strong></div>').join('');
 by('detail').innerHTML=vals.map((z,j)=>'<tr><td style="color:'+colors[j]+'">'+labels[j]+'</td><td>'+z[6].toFixed(4)+'</td><td>'+z[4].toFixed(4)+'</td><td class="hide">'+z[5].toFixed(2)+'</td><td>'+fmt(z[3])+'</td></tr>').join('');
 by('readout').textContent=f+' Hz';btns.forEach(b=>b.setAttribute('aria-pressed',+b.dataset.i===sel));
 const svg=by('plot'),W=Math.max(270,svg.clientWidth),H=W<550?248:314;
 const x=v=>50+(W-69)*Math.log(v/2)/Math.log(225),y=v=>15+(H-54)*(3-Math.log10(Math.max(.001,v)))/6;
 svg.setAttribute('viewBox','0 0 '+W+' '+H);
 let s='';for(let k=-3;k<=3;k++){let v=10**k; s+='<path stroke="#d8e5e5" d="M50 '+y(v)+'H'+(W-19)+'"/><text x="44" y="'+(y(v)+4)+'" text-anchor="end">'+v+'%</text>'}
 for(let v of (W<550?[2,10,40,100,450]:[2,5,10,20,40,75,125,210,450]))s+='<text x="'+x(v)+'" y="'+(H-15)+'" text-anchor="middle">'+v+'</text>';
 s+='<path stroke="#183949" stroke-dasharray="3 4" d="M'+x(f)+' 10V'+(H-39)+'"/>';
 cur.forEach((a,i)=>{if(!flags[i].checked)return;
 s+='<polyline fill="none" stroke-width="2" stroke="'+colors[i]+'" points="'+a.map(z=>x(z[2])+','+y(z[3])).join(' ')+'"/>';
 for(const z of a)s+='<circle cx="'+x(z[2])+'" cy="'+y(z[3])+'" r="'+(z[2]===f?5:2.6)+'" fill="'+colors[i]+'" stroke="white"/>'});
 svg.innerHTML=s;}
hz.oninput=load.onchange=update;flags.forEach(c=>c.onchange=update);btns.forEach(b=>b.onclick=()=>{hz.value=b.dataset.i;update()});window.addEventListener('resize',update);update()
</script></html>
"""


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--write",action="store_true")
    args=cli.parse_args()
    page=render()
    if args.write:
        PAGE.write_bytes(page)
    assert PAGE.read_bytes()==page
    print("PASS 192 mechanical and 16 current response samples")
