"""Build a self-contained, offline Japanese technical report (HTML5)."""
from __future__ import annotations
from html import escape
from pathlib import Path
import sys
import base64
import hashlib
import json
import re
import subprocess
import markdown_it
import figures
import tables

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
KA=HERE/"node_modules"/"katex"
OUT=ROOT/"docs"/"ExtraordinaryFEM_technical_report_2026-12-16.html"

INPUTS="""report_sample.json report_fields.npz report_rf.csv
coupled_ring.json coupled_ring_profiles.csv coupled_mixture.json coupled_fixed.json coupled_vibration.json coupled_ghz_a.json
fields.json kinetic_pressure.json wave_mesh.json orbit_mesh.json orbits.json ghz.json
swarm.csv drift.json argon_swarm.json argon_levels.json
pic_comparison.json pic_profiles.csv rf_fluid.json ddan.json zapdos.json
yasaka.json yasaka_profiles.csv nagatsu.json kang_2011_summary.json shin_2022_summary.json
edge.json design.json design_wide.json
performance_initial.json algorithm_initial.json window_initial.json""".split()

def katex_css():
    s=(KA/"dist/katex.min.css").read_text(encoding="utf8")
    def replace(m):
        path=KA/"dist"/m[1]
        src=base64.b64encode(path.read_bytes()).decode()
        return f'src:url("data:font/woff2;base64,{src}") format("woff2")'
    s,n=re.subn(r'src:url\((fonts/[\w-]+\.woff2)\)[^;}]+',replace,s)
    assert n and "url(fonts/" not in s
    return s

def formulas(tex):
    result=subprocess.run(["node",str(HERE/"tex.mjs")],input=json.dumps(tex).encode("utf8"),capture_output=True)
    if result.returncode:
        print(result.stderr.decode("utf8","replace")[:1500])
        raise RuntimeError("TeX typesetting failed")
    return json.loads(result.stdout)

def checksums():
    vals=[]
    for key in INPUTS:
        path=ROOT/"validation"/key
        vals.append([escape(key),'<div class="hash">'+hashlib.sha256(path.read_bytes()).hexdigest()+'</div>'])
    return tables.grid(["validation/ 以下のファイル名","生成時の SHA-256"],vals,cls="files")

def build():
    content=(HERE/"manuscript.md").read_text(encoding="utf8")
    bib=json.loads((HERE/"bibliography.json").read_text(encoding="utf8"))
    plots=figures.render()
    lists=tables.render()
    md=markdown_it.MarkdownIt("commonmark",{"html":True,"linkify":False}).enable("table")
    tex=[]
    references=[]
    count={"figure":0,"table":0,"equation":0}
    def cite(m):
        tag=m[1]
        if tag not in bib:raise ValueError("Unknown citation "+tag)
        if tag not in references:references.append(tag)
        n=references.index(tag)+1
        return f'<sup class="cite"><a href="#ref-{tag}" title="{escape(bib[tag][0])}">[{n}]</a></sup>'
    def formula(m):
        display=bool(m[1]=="$$")
        source=m[2].strip()
        item=len(tex)
        tex.append(dict(tex=source,displayMode=display))
        out=f"##EFMATH{item}##"
        if display:
            count["equation"]+=1
            out=(f'<div class="eq" id="eq-{count["equation"]}"><div class="math">{out}</div>'
                 f'<span class="eqno">({count["equation"]})</span></div>'
                 f'<div class="texsource"><button type="button" class="copy">TeX をコピー</button><pre>{escape(source)}</pre></div>')
        return out
    def fig(m):
        kind,name,description=m.groups()
        count[kind]+=1
        table=kind=="table"
        label=("表" if table else "図") + " " + str(count[kind])
        caption=f'<b>{label}</b>{description}'
        body=(f'<div class="tabcap">{caption}</div>'+lists[name] if table else
              '<div class="plotbox">'+plots[name]+'</div><figcaption>'+caption+"</figcaption>")
        return f'<figure id="{kind}-{name}" class="{name}">{body}</figure>'
    def bibliography():
        out=[]
        for k in references:
            author,citation,url=bib[k]
            out.append(f'<li id="ref-{k}">{escape(author)} <a href="{escape(url)}">{escape(citation)}</a></li>')
        return '<ol class="ref-list">'+''.join(out)+'</ol>'
    parts=re.split(r"(?m)^@@ ([-a-z0-9]+) \| (.+?) \| (.+?)$",content)
    blocks=[]
    anchors=[]
    for i in range(1,len(parts),4):
        tag,short,title,body=parts[i:i+4]
        idx=len(blocks)
        num=f"{idx:02d}"
        header=f'<h2><span class="n">{num}</span>{escape(title)}</h2>'
        if tag=="summary":
            header=('<div class="masthead"><b>ExtraordinaryFEM　技術報告</b><span>2026 年 12 月 16 日　｜　0.1.0</span></div>'
                f'<h1>{escape(title)}</h1><div class="byline">300 mm ウェハ用 Ar/N₂ 表面波放電を対象とした数値実装と検証結果</div>')
        anchors.append(f'<a href="#{tag}"><span class="index">{num}</span>{escape(short)}</a>')
        body=re.sub(r"\[@([\w-]+)\]",cite,body)
        body=re.sub(r"(?ms)(\$\$|\$)(.*?)\1",formula,body)
        body=md.render(body)
        body=re.sub(r'<p>%(figure|table) ([a-z]+) (.*?)</p>',fig,body)
        body=body.replace('<table>','<table class="prose">')  # generated numerical tables have explicit classes
        body=re.sub(r'<table class="prose">(.+?)</table>',r'<div class="table-scroll"><table class="prose">\1</table></div>',body,flags=re.S)
        if tag=="refs":
            body=body.replace('<p>%refs</p>',bibliography())
        if tag=="data":
            md_license=escape((KA/"LICENSE").read_text(encoding="utf8"))
            body=body.replace('<p>%files</p>','<details><summary>使用した計算記録とファイルの照合値</summary>'+checksums()+'</details>'
                '<details><summary>数式組版ソフトウェアの使用許諾</summary><pre>'+md_license+'</pre></details>')
        blocks.append(f'<section id="{tag}">'+header+body+'</section>')
    math=formulas(tex)
    article=re.sub(r'##EFMATH(\d+)##',lambda m:math[int(m[1])],'\n'.join(blocks))
    if re.search(r'<p>%|##EFMATH|\[@|katex-error',article):raise ValueError("Unexpanded manuscript directive")
    assert article.count('annotation encoding="application/x-tex"')==len(tex)
    assert set(references)==set(bib),set(bib)-set(references)
    style=katex_css()+'\n'+(HERE/"style.css").read_text(encoding="utf8")
    js=(HERE/"reader.js").read_text(encoding="utf8")
    page=f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="referrer" content="no-referrer">
<meta name="color-scheme" content="light">
<title>ExtraordinaryFEM 0.1.0　軸対称電磁場・低温プラズマ連成解析の実装と検証</title>
<style>{style}</style>
</head>
<body><div class="layout">
<nav aria-label="目次"><details open id="toc"><summary>目次・表示設定</summary>
<header>ExtraordinaryFEM<small>技術報告　2026.12.16</small></header>
<div class="tools"><button type="button" aria-pressed="false" id="tex">TeX 原文</button>
<button type="button" id="print">印刷</button></div>
<div class="links">{''.join(anchors)}</div></details></nav>
<main><article>{article}</article></main></div>
<script>{js}</script></body></html>"""
    OUT.parent.mkdir(parents=True,exist_ok=True)
    OUT.write_text(page,encoding="utf8",newline="\n")
    print(OUT,"bytes",OUT.stat().st_size,"sources",len(references),"sections",len(blocks),"formulas",len(tex),count)

if __name__=="__main__":
    build()
