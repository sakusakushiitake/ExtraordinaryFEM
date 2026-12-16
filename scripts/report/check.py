"""Offline rendering and pagination regression checks in Microsoft Edge."""

from pathlib import Path
import os

import pymupdf
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "docs/ExtraordinaryFEM_technical_report_2026-12-16.html"
TMP = ROOT / ".cache"
TMP.mkdir(exist_ok=True)


def run():
    with sync_playwright() as driver:
        browser=driver.chromium.launch(channel="msedge",headless=True)
        context=browser.new_context(viewport={"width":1440,"height":970},offline=True)
        page=context.new_page()
        errors=[]
        page.on("pageerror",lambda e:errors.append(str(e)))
        page.on("request",lambda r: errors.append("External "+r.url[:120]) if not r.url.startswith(("file:", "data:")) else None)
        page.goto(REPORT.as_uri())
        page.evaluate("document.fonts.ready")
        page.screenshot(path=TMP/"report-cover.png")
        for tag in ("apparatus","fields","transport","flux"):
            page.locator("#"+tag).screenshot(path=TMP/f"report-{tag}.png")
        print(page.title(),page.evaluate("""() => {
          const n = s=>document.querySelectorAll(s).length
          return [n('section'),n('figure'),n('.katex'),n('annotation'),n('.eq'),n('ol li'),n('svg')]
        }"""))
        assert page.locator('section').count() == page.locator('nav a').count()==19
        assert page.locator('.eq').count() == page.locator('.texsource').count()==15
        assert page.locator('annotation[encoding="application/x-tex"]').count()==page.locator('.katex').count()>=140
        assert not page.locator('.katex-error').count()
        assert not page.evaluate("""()=>Array.from(document.querySelectorAll("a[href^='#']")).filter(e=>!document.getElementById(e.hash.substring(1))).map(e=>e.hash)""")
        assert not page.evaluate("""()=>Array.from(document.fonts).filter(f=>f.status==='error').map(f=>f.family)""")
        for width in (1440,1150,768,390):
            page.set_viewport_size({"width":width,"height":844})
            page.wait_for_timeout(100)
            spill = page.evaluate("""()=>[document.body.scrollWidth,document.documentElement.scrollWidth,innerWidth,
                [...document.querySelectorAll('article section')].filter(e=>e.scrollWidth>e.clientWidth+1).map(s=>s.id)]""")
            print("screen",spill)
            assert spill[1]<=width+1
        page.evaluate("scrollTo(0,0)")
        page.screenshot(path=TMP/"report-mobile.png")
        page.locator("#toc summary").click()
        page.locator('#tex').click()
        assert page.locator('.texsource:visible').count()==15
        page.locator("#toc summary").click()
        page.locator('nav a[href="#transport"]').click()
        page.wait_for_url("**#transport")
        assert page.locator('#transport').bounding_box()['y']>=39
        page.set_viewport_size({"width":1440,"height":970})
        page.locator('#tex').click()
        assert page.locator('.texsource:visible').count()==0
        page.emulate_media(media='print')
        page.set_viewport_size({"width":665,"height":990})
        print('print',page.evaluate("""()=>[...document.querySelectorAll('section')].map(s=>s.id+' '+s.scrollWidth+'x'+s.scrollHeight)"""))
        print("print overflow",page.evaluate("""()=>[...document.querySelectorAll('.math, table, .plot')].filter(e=>e.offsetWidth&&(e.scrollWidth>e.clientWidth+2||e.offsetWidth>667)).map(s=>[s.closest('section').id,s.className,s.scrollWidth,s.clientWidth])"""))
        path=TMP/'report-print.pdf'
        page.pdf(path=path,prefer_css_page_size=True,print_background=True)
        assert not errors,errors
        browser.close()
    with pymupdf.open(path) as pdf:
        print("pages",len(pdf))
        os.makedirs(TMP/"proof",exist_ok=True)
        for i,p in enumerate(pdf):
            blocks=[b for b in p.get_text("blocks") if b[1]>34 and b[1]<798]
            if blocks:
                print(i+1,len(blocks),int(max(b[2] for b in blocks)),int(max(b[3] for b in blocks)),blocks[0][4].replace('\n',' ')[:40])
            p.get_pixmap(matrix=pymupdf.Matrix(1.12,1.12),alpha=False).save(TMP/"proof"/f"{i+1}.png")
        assert len(pdf)==19
if __name__=="__main__":
    run()
