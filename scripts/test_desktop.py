"""Smoke test of the real Windows WebView2 host with an isolated user profile."""
from __future__ import annotations
from pathlib import Path
from threading import Thread
import secrets
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))


def main():
    import webview
    from extraordinaryfem.api import serve
    home=ROOT/".cache"/("desktop-"+secrets.token_hex(5))
    home.mkdir(parents=True)
    start=webview.start
    create=webview.create_window
    def hidden(*args,**kwargs):
        return create(*args,**kwargs,hidden=True)
    ok=[]
    def check():
        w=webview.windows[0]
        try:
            stop=time.monotonic()+45
            while time.monotonic()<stop:
                time.sleep(.4)
                try:
                    text=w.evaluate_js("document.body.innerText")
                except Exception:
                    continue
                if "プラズマ吸収" in text and "収束" in text:
                    ok.append(w.evaluate_js("!!window.chrome.webview && document.querySelectorAll('canvas').length>0"))
                    break
        finally:w.destroy()
    def instrument(**kwargs):
        return start(check,storage_path=str(home/"profile"),**kwargs)
    webview.create_window=hidden
    webview.start=instrument
    serve(home,0,desktop=True)
    if ok!=[True]:raise RuntimeError("WebView2 did not render a completed plasma job")
    print("Windows WebView2 loaded the solver and rendered the result.")

if __name__=="__main__":main()
