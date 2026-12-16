"use strict";
const $=id=>document.getElementById(id)
const reader=$("toc")
const narrow=matchMedia("(max-width:1140px)")
function screen(){reader.open=!narrow.matches}
screen()
narrow.addEventListener("change",screen)
reader.addEventListener("click",ev=>{if(narrow.matches && ev.target.closest("a"))reader.open=false})
const anchors=Array.from(reader.querySelectorAll(".links a"))
const sections=Array.from(document.querySelectorAll("article section"))
let active
function position(){
 let n=0
 sections.forEach((s,i)=>{if(s.getBoundingClientRect().top<95)n=i})
 if(active===n)return
 if(active!==undefined)anchors[active].removeAttribute("aria-current")
 anchors[n].setAttribute("aria-current","location")
 active=n
}
position()
window.addEventListener("scroll",position,{passive:true})
$("print").addEventListener("click",()=>window.print())
$("tex").addEventListener("click",()=>{
 const target=sections[active]
 const offset=target.getBoundingClientRect().top
 const v=document.body.classList.toggle("showtex")
 $("tex").setAttribute("aria-pressed",String(v))
 window.scrollBy(0,target.getBoundingClientRect().top-offset)
 if(narrow.matches)reader.open=false
})
document.querySelectorAll("button.copy").forEach(b=>b.addEventListener("click",async()=>{
 const pre=b.nextElementSibling
 try{await navigator.clipboard.writeText(pre.textContent);b.textContent="コピー済み"}
 catch(e){
   const r=document.createRange();r.selectNodeContents(pre)
   getSelection().removeAllRanges()
   getSelection().addRange(r)
   b.textContent="Ctrl+C でコピー"
 }
 setTimeout(()=>{b.textContent="TeX をコピー"},1800)
}))
