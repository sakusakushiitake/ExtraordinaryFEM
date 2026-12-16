"""Generate the figures from the tabulated measurements and solved fields."""
from html import escape
import base64
import csv
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

ROOT=Path(__file__).resolve().parents[2]
V=ROOT/"validation"

def data(stem):
    return json.loads((V/(stem+".json")).read_text(encoding="utf8"))

def rows(stem):
    with (V/(stem+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

blue="#005f94"
red="#ac4924"
teal="#008074"
ink="#172e43"
grid="#d6dfe4"
neutral="#516a7c"

def fmt(x):
    return f"{x:.2f}".rstrip("0").rstrip(".").replace("-","−")

def text(x,y,label,*,size=14,color=ink,anchor="start",weight=400):
    return f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" fill="{color}" text-anchor="{anchor}" font-weight="{weight}">{escape(str(label))}</text>'

def line(x1,y1,x2,y2,color=neutral,w=1,dash=""):
    dashattr=f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{color}" stroke-width="{w}"{dashattr}/>'

def rect(x,y,w,h,fill="none",stroke="none"):
    return f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{fill}" stroke="{stroke}"/>'

def dot(x,y,color,radius=3,hollow=False,title=""):
    return f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{"white" if hollow else color}" stroke="{color}" stroke-width="1.35"><title>{escape(title)}</title></circle>'

def svg(label,height,parts,width=900):
    return (f'<svg class="plot" role="img" aria-label="{escape(label)}" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">'
      f'<title>{escape(label)}</title>'+"".join(parts)+'</svg>')

def path(vertices,stroke,fill="none",w=2,dash="",closed=False):
    co=" ".join(f"{x:.2f},{y:.2f}" for x,y in vertices)
    kind="polygon" if closed else "polyline"
    d=f' stroke-dasharray="{dash}"' if dash else ""
    return f'<{kind} points="{co}" fill="{fill}" stroke="{stroke}" stroke-width="{w}" stroke-linejoin="round"{d}/>'

def apparatus():
    sample=data("report_sample")
    # Plot the right meridional section only. All coordinates in mm.
    convert=lambda r,z:(86+1.36*r,378-1.36*z)
    a=[]
    for tag in sample["geometry"]:
        pts=[convert(1000*r,1000*z) for r,z in tag["points"]]
        paint=["#e6f1f6","#b7d3ca","#f4f7f8"][tag["material"]]
        if tag["material"]==2 and max(z for r,z in tag["points"])<.1:paint="#f4ddbd"
        a.append(path(pts,ink,paint,w=1.5,closed=True))
    for z in [-20,0,50,100,150,200,250]:
        x,y=convert(0,z)
        a.extend([line(x-6,y,x,y),text(x-10,y+5,fmt(z),anchor="end")])
    a.extend([text(14,20,"z / mm",size=14),line(*convert(0,-20),*convert(0,264),neutral,1,"6 5")])
    for r in [0,50,100,150,200,235]:
        x,y=convert(r,-20)
        a.extend([line(x,y,x,y+5),text(x,y+21,r,anchor="middle")])
    a.append(text(461,425,"r / mm",anchor="middle"))
    a.append(line(*convert(0,0),*convert(150,0),blue,5))
    a.append(line(*convert(150,0),*convert(158,0),red,5))
    a.append(line(*convert(235,121),*convert(235,130),teal,6))
    a.append(line(*convert(203,-20),*convert(235,-20),teal,6))
    a.append(text(*convert(86,82),"Ar + N₂",size=19,anchor="middle",weight=600))
    a.append(text(*convert(86,61),"10 Pa",anchor="middle"))
    a.append(text(*convert(86,136),"石英",anchor="middle",weight=600))
    a.append(text(*convert(119,6),"シース",size=13,anchor="middle"))
    for r,z,h,s,t in [(31,247,32,"内側同軸線路","18.75–43.17 mm"),
                    (75,215,82,"外側同軸線路","45.42–104.57 mm"),
                    (177,166,139,"分配空洞・環状開口","中心半径 29.25 / 177 mm"),
                    (229,140,192,"誘電体窓","厚さ 20 mm"),
                    (235,125,239,"ガス導入部","高さ 9 mm"),
                    (138,0,312,"ウェハ・同電位リング","半径 150 mm・幅 8 mm"),
                    (219,-20,389,"排気部","幅 32 mm")]:
        x,y=convert(r,z)
        a.extend([path([(x,y),(425,y),(456,h),(482,h)],neutral,w=1.),dot(x,y,neutral,2.2),
                  text(495,h+5,s,size=16,weight=600),text(495,h+24,t,size=14,color=neutral)])
    # The two ports are directly above the axis. The horizontal leaders for
    # ports are schematic; all filled regions retain physical aspect ratio.
    return svg("軸対称断面の右半分。軸は r = 0、ウェハ面は z = 0。",441,a,795)

def plot(x0,y0,width,height,title,xname,xt,yt,curves,*,xl=None,yl=None,logx=False,logy=False):
    xa,xb=xl or (xt[0],xt[-1])
    ya,yb=yl or (yt[0],yt[-1])
    f=np.log10 if logx else lambda x:x
    g=np.log10 if logy else lambda y:y
    X=lambda x:x0+width*(f(x)-f(xa))/(f(xb)-f(xa))
    Y=lambda y:y0+height-height*(g(y)-g(ya))/(g(yb)-g(ya))
    a=[text(x0-4,y0-17,title,size=16,weight=600)]
    for x in xt:
        label=f"{int(x/1000)}k" if x>=1000 else fmt(x)
        a.extend([line(X(x),y0,X(x),y0+height,grid,.85),text(X(x),y0+height+20,label,anchor="middle")])
    for y in yt:
        a.extend([line(x0,Y(y),x0+width,Y(y),grid,.85),text(x0-9,Y(y)+5,fmt(y),anchor="end")])
    a.extend([line(x0,y0,x0,y0+height),line(x0,y0+height,x0+width,y0+height),
              text(x0+width/2,y0+height+42,xname,anchor="middle",size=15)])
    for i,(label,pts,color,mark,dash) in enumerate(curves):
        if not len(pts): raise ValueError(label)
        xy=[(X(x),Y(y)) for x,y in pts]
        if any(not (x0-.01<=x<=x0+width+.01 and y0-.01<=y<=y0+height+.01) for x,y in xy):
            raise ValueError((label,min(p[1] for p in pts),max(p[1] for p in pts),yl))
        if dash!="only":a.append(path(xy,color,w=2.45,dash=dash))
        if mark:
            a.extend(dot(x,y,color,3,mark=="o",f"{label}  {xx:.4g}, {yy:.4g}") for (x,y),(xx,yy) in zip(xy,pts))
        if len(curves)>1:
            x=x0+width*i/len(curves)
            y=y0+height+67
            if dash!="only":a.append(line(x,y,x+27,y,color,2.4,dash))
            if mark:a.append(dot(x+12,y,color,3,mark=="o"))
            a.append(text(x+34,y+5,label,color=ink,size=14))
    return "".join(a)

def radii():
    rows6=[d for d in rows("coupled_ring_profiles") if d["index"]=="6"]
    d=data("coupled_ring")["history"][6]
    def series(key):
        mu=d["full_wafer"][key]["mean"]
        return [(float(q["r"])*1000,float(q[key])/mu) for q in rows6]
    a=[]
    for i,(z,t) in enumerate([("ion_flux","(a)  総イオン束"),("N_flux","(b)  N 原子束")]):
        f=series(z)
        a.append(plot(57+i*450,40,363,185,t+" / 面積平均","半径  r  / mm",[0,30,60,90,120,150],
            [.6,.8,1.,1.2,1.4],[("半径方向分布",f,blue if not i else red,"",""),
                           ("面積平均",[(0.,1.),(150.,1.)],neutral,"","5 4")]))
    return svg("ウェハ面の総イオン束と窒素原子束。縦軸はそれぞれの全面での平均に対する比。",305,a)

def phase():
    s=rows("report_rf")
    def series(key,scale=1):
        p=[(float(t["phase_deg"]),float(t[key])*scale) for t in s]
        return p+[(360.,p[0][1])]
    a=[]
    for i,(name,scale,title,ticks) in enumerate([
        ("wafer_voltage",.001,"(a)  電極電圧 / kV",[-2.4,-1.8,-1.2,-.6,0]),
        ("current",1,"(b)  電流 / A",[-6,-3,0,3,6]),
        ("sheath_width",1e3,"(c)  シース幅 / mm",[0,6,12,18,24])]):
        curves=[(title,series(name,scale),[blue,red,teal][i],"","")]
        a.append(plot(54+300*i,36,218,155,title,"位相 / °",[0,90,180,270,360],ticks,curves,yl=(-2.4,.3) if not i else None))
    return svg("13.56 MHz の周期定常解。ウェハ電圧、電流、シース幅。",242,a)

def fieldmaps():
    # Color interpolation along a monotonically lightening path.
    def rgb(x):
        anchors=np.array([[21,28,70],[33,68,128],[19,110,147],[0,151,156],[110,189,138],[216,216,96],[255,245,185]],float)
        t=np.linspace(0,1,len(anchors))
        return np.stack([np.interp(x,t,v) for v in anchors.T],axis=2).astype("uint8")
    def bitmap(x,y,w,h,c):
        buf=io.BytesIO()
        Image.fromarray(c).save(buf,format="PNG",optimize=True)
        s=base64.b64encode(buf.getvalue()).decode()
        return f'<image x="{x}" y="{y}" width="{w}" height="{h}" preserveAspectRatio="none" href="data:image/png;base64,{s}"/>'
    cbar=rgb(np.linspace(0.,1.,400)[None,:])
    z=np.load(V/"report_fields.npz")
    a=[]
    for j,(key,label,ticks,islog,scale) in enumerate([
        ("ne","(a)  電子密度  log₁₀(nₑ / m⁻³)",[13.5,14.5,15.5,16.5,17.5],True,1.),
        ("Te","(b)  電子温度  Tₑ / eV",[.7,1.1,1.5,1.9,2.3],False,1.),
        ("q_mw","(c)  吸収電力密度  log₁₀(Q / W m⁻³)",[0.,1.5,3.,4.5,6.,7.5],True,1.),
        ("N","(d)  N 原子密度  n(N) / 10¹⁹ m⁻³",[0,.3,.6,.9,1.2],False,1.e-19)]):
        x,y=65+450*(j%2),40+333*(j//2)
        w,h=356,227
        lo,hi=ticks[0],ticks[-1] if key!="Te" else 2.4
        m=z[key][::-1,:].astype(float)*scale
        if islog:m=np.log10(np.maximum(1.e-50,m))
        mask=~np.isfinite(m)
        c=rgb(np.where(mask,0,(m-lo)/(hi-lo)))
        c[mask]=[237,241,242]
        a.extend([text(x-7,y-18,label,size=16,weight=600),bitmap(x,y,w,h,c),rect(x,y,w,h,stroke=neutral),
            text(x-53,y-3,"z",size=14),text(x+w+14,y+h+5,"r",size=14)])
        # Use displayed tick labels for lengths. The z=0 electrode is separate.
        X=lambda r:x+w*r/235
        Y=lambda z:y+h*(130-z)/150
        for R in (0,50,100,150,200,235):
            a.extend([line(X(R),y+h,X(R),y+h+5),text(X(R),y+h+19,R,anchor="middle",size=13)])
        for Z in (-20,0,50,100,130):
            a.extend([line(x-5,Y(Z),x,Y(Z)),text(x-7,Y(Z)+5,fmt(Z),anchor="end",size=13)])
        a.append(line(X(0),Y(0),X(150),Y(0),ink,3.5))
        a.append(line(X(150),Y(0),X(158),Y(0),red,3.5))
        a.append(bitmap(x,y+h+32,w,11,cbar))
        for t in ticks:
            xx=x+w*(t-lo)/(hi-lo)
            a.extend([line(xx,y+h+44,xx,y+h+47),text(xx,y+h+61,fmt(t),anchor="middle",size=13)])
    return svg("基準計算の電子密度、電子温度、マイクロ波吸収電力密度、窒素原子密度。",673,a)

def refinement():
    d=data("coupled_ring")["history"][:7]
    def series(get):
        return [(k["mesh"]["nodes"],get(k)) for k in d]
    a=[]
    xt=[3000,10000,30000,100000,220000]
    for j,(title,ticks,curves) in enumerate([
        ("(a)  吸収電力 / W",[440,445,450,455,460,465],
            [("吸収電力",series(lambda x:x["values"]["absorbed"]),blue,"o","")]),
        ("(b)  全面の変動係数 / %",[8,10,12,14,16,18,20],
            [(label,series(lambda x:100*x["full_wafer"][key]["cv"]),col,"o",dash)
             for label,key,col,dash in (("総イオン","ion_flux",blue,""),("N 原子","N_flux",red,"5 3"))])]):
        a.append(plot(57+j*450,33,353,178,title,"総節点数（対数目盛）",xt,ticks,curves,xl=(2400,260000),logx=True))
    return svg("主電力と粒子束の格子依存性。",290,a)

def reference_pic():
    table=rows("pic_profiles")
    a=[]
    for j,pressure in enumerate((20,40,80)):
        block=[d for d in table if int(d["pressure_Pa"])==pressure]
        p=lambda get:[(float(d["z/d"]),get(d)) for d in block]
        curves=[("本計算",p(lambda d:float(d["ExtraordinaryFEM"])),blue,"",""),
            ("公開平均",p(lambda d:.5*(float(d["PIC-INP"])+float(d["PIC-ITAP"]))),red,"","6 4")]
        a.append(plot(51+300*j,38,225,178,f"({chr(97+j)})  {pressure} Pa","z / d",[0,.25,.5,.75,1.],[0,.7,1.4,2.1,2.8],curves))
    return svg("平行平板試験の周期平均イオン密度。PIC-ITAP と PIC-INP の平均を併記。",297,a)

def yasaka():
    a=[]
    for j,pin in enumerate([290,450]):
        block=[d for d in rows("yasaka_profiles") if int(float(d["inner_W"]))==pin]
        def p(key):return [(float(d["r_mm"]),float(d[key])) for d in block]
        curves=[("計算",p("modeled_A_m2"),blue,"",""),("実験図読取",p("measured_A_m2"),red,"o","only")]
        a.append(plot(56+450*j,38,360,200,f"({chr(97+j)})  内側 {pin} W  ·  外側 180 W","半径  r / mm",
                      [0,30,60,90,120,150],[50,65,80,95,110,125,140],curves))
    return svg("Yasaka らのイオン飽和電流密度の半径分布との比較。",320,a)

def drift():
    a=[]
    for j,name in enumerate(["Ar","N2"]):
        rec=[d for d in data("drift")["rows"] if d["target"]==name]
        def p(f):return [(d["settings"]["field_td"],f(d)*1.e-3) for d in rec]
        curves=[("重心速度",p(lambda d:d["stats"]["bulk_velocity"]),blue,".",""),
                ("平均流速",p(lambda d:d["stats"]["flux_velocity"]),teal,"","5 4"),
                ("実験",p(lambda d:d["vs_observation"]["bulk_mps"]),red,"o","only")]
        a.append(plot(52+450*j,36,368,182,["(a)  Ar  ·  293 K","(b)  N₂  ·  296.5 K"][j],"E / N  (Td)",
            [0,60,120,180,240,300] if not j else [0,45,90,135,180],[0,70,140,210,280],curves))
    return svg("電子群の重心速度と平均流速。ドリフト管測定値は重心速度。",296,a)

def render():
    return {k:fun() for k,fun in {"apparatus":apparatus,"fields":fieldmaps,"phase":phase,
             "radii":radii,"refinement":refinement,"pic":reference_pic,"yasaka":yasaka,"drift":drift}.items()}

if __name__=="__main__":
    for name,fig in render().items():
        print(name,len(fig))
