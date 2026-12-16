import {hasNode,hasCell,type Result,type Point} from "./types"

// A vector choice names its two components; the arrays are fetched on demand.
export type VectorChoice={id:string,title:string,r:string,z:string,gas:boolean,nodal:boolean,location:"nodes"|"cells"}
type Field={r:ArrayLike<number>,z:ArrayLike<number>,gas:boolean,nodal:boolean}
export function vectorChoices(res:Result|null){
 const choices:VectorChoice[]=[]
 if(!res)return choices
 function add(title:string,r:string,z:string,gas=false){
  const nodal=hasNode(res,r),has=nodal?hasNode:hasCell
  if(has(res,r)&&has(res,z))choices.push({id:r,title,r,z,gas,nodal,location:nodal?"nodes":"cells"})
 }
 add("電力流","Poynting_r","Poynting_z")
 add("Ar⁺ 速度","Ar_plus_ur","Ar_plus_uz",true)
 add("N₂⁺ 速度","N2_plus_ur","N2_plus_uz",true)
 add("N⁺ 速度","N_plus_ur","N_plus_uz",true)
 add("ガス流速","velocity_r","velocity_z",true)
 add("電場","Er","Ez")
 add("電場 · 実部","Er_re","Ez_re")
 add("磁束密度 · 実部","Br_re","Bz_re")
 add("無効電力流","reactive_r","reactive_z")
 add("局所波数","phase_k_r","phase_k_z")
 add("内側電場 · 実部","Er_inner_re","Ez_inner_re")
 add("外側電場 · 実部","Er_outer_re","Ez_outer_re")
 add("バイアス電場 · 実部","bias_Er_re","bias_Ez_re",true)
 return choices
}
export function vectorData(res:Result,choice:VectorChoice):Field|undefined{
 const r=res[choice.location][choice.r],z=res[choice.location][choice.z]
 return r&&z?{r,z,gas:choice.gas,nodal:choice.nodal}:undefined
}
// Re-sample in viewport coordinates so a refined mesh does not crowd
// arrow glyphs. Never integrate across an empty or masked grid square.
export class VectorLayer{
 private nx:number
 private ny:number
 private dx:Float64Array
 private dy:Float64Array
 private valid:Uint8Array
 private step=2
 constructor(private field:Field,width:number,height:number,private ratio:number){
  this.nx=Math.ceil(width/this.step)+1
  this.ny=Math.ceil(height/this.step)+1
  this.dx=new Float64Array(this.nx*this.ny)
  this.dy=new Float64Array(this.dx.length)
  this.valid=new Uint8Array(this.dx.length)
 }
 // sx, sy: node positions in device pixels for the current mirror sign.
 triangle(sx:ArrayLike<number>,sy:ArrayLike<number>,a:number,b:number,d:number,e:number,material:number,sign:number){
  const f=this.field
  if(f.gas&&material!==0)return
  const ax=sx[a],ay=sy[a],bx=sx[b],by=sy[b],cx=sx[d],cy=sy[d]
  const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
  const p=this.ratio*this.step
  const x1=Math.max(0,Math.ceil(Math.min(ax,bx,cx)/p)),x2=Math.min(this.nx-1,Math.floor(Math.max(ax,bx,cx)/p))
  const y1=Math.max(0,Math.ceil(Math.min(ay,by,cy)/p)),y2=Math.min(this.ny-1,Math.floor(Math.max(ay,by,cy)/p))
  for(let y=y1;y<=y2;y++)for(let x=x1;x<=x2;x++){
   const u=((by-cy)*(x*p-cx)+(cx-bx)*(y*p-cy))/det
   const v=((cy-ay)*(x*p-cx)+(ax-cx)*(y*p-cy))/det
   if(u<-1e-6||v<-1e-6||u+v>1.000001)continue
   const i=y*this.nx+x
   this.dx[i]=sign*(f.nodal?u*f.r[a]+v*f.r[b]+(1-u-v)*f.r[d]:f.r[e])
   this.dy[i]=-(f.nodal?u*f.z[a]+v*f.z[b]+(1-u-v)*f.z[d]:f.z[e])
   this.valid[i]=1
  }
 }
 private dir(x:number,y:number):Point|null{
  const a=Math.floor(x),b=Math.floor(y)
  if(a<0||b<0||a+1>=this.nx||b+1>=this.ny)return null
  const i=a+b*this.nx,j=i+this.nx
  if(!(this.valid[i]&&this.valid[j]&&this.valid[i+1]&&this.valid[j+1]))return null
  const u=x-a,v=y-b
  const mix=(d:Float64Array)=>(1-v)*((1-u)*d[i]+u*d[i+1])+v*((1-u)*d[j]+u*d[j+1])
  const px=mix(this.dx),py=mix(this.dy),len=Math.hypot(px,py)
  return len>0?[px/len,py/len]:null
 }

 paint(c:CanvasRenderingContext2D,stream:boolean){
  c.save()
  const gap=stream?9:13,step=this.step
  const occupied=new Uint8Array(this.valid.length)
  const path=new Path2D()
  const arrow=(x:number,y:number,[u,v]:Point,stick:boolean)=>{
   x*=step;y*=step
   if(stick){path.moveTo(x-6*u,y-6*v);path.lineTo(x+6*u,y+6*v)}
   path.moveTo(x+u-3*v,y+v+3*u)
   path.lineTo(x+6*u,y+6*v)
   path.lineTo(x+u+3*v,y+v-3*u)
  }
  const cell=(x:number,y:number)=>Math.round(x)+Math.round(y)*this.nx
  for(let y=7;y<this.ny;y+=gap)for(let x=7;x<this.nx;x+=gap){
   const seed=this.dir(x,y)
   if(!seed||occupied[cell(x,y)])continue
   if(!stream){arrow(x,y,seed,true);continue}
   const trace=(sign:number)=>{
    let u=x,v=y,d:Point|null=seed
    const points:Point[]=[]
    for(let k=0;k<240&&d;k++){
     const m=this.dir(u+.5*sign*d[0],v+.5*sign*d[1])
     if(!m)break
     u+=sign*m[0];v+=sign*m[1]
     d=this.dir(u,v)
     if(!d||d[0]*m[0]+d[1]*m[1]<0||occupied[cell(u,v)]||(k>12&&Math.hypot(u-x,v-y)<1.2))break
     points.push([u,v])
    }
    return points
   }
   const a=trace(-1).reverse(),b=trace(1)
   const points=[...a,[x,y] as Point,...b]
   if(points.length<6)continue
   path.moveTo(points[0][0]*step,points[0][1]*step)
   for(const [k,[u,v]] of points.entries()){
    path.lineTo(u*step,v*step)
    if(k%38===Math.min(18,Math.floor(points.length/2))){
     const d=this.dir(u,v)
     if(d)arrow(u,v,d,false)
    }
    if(k%2===0){
     for(let t=-5;t<=5;t++)for(let r=-5;r<=5;r++){
      if(t*t+r*r<=25&&u+r>=0&&u+r<this.nx)occupied[cell(u+r,v+t)]=1
     }
    }
   }
  }
  c.lineJoin="round";c.lineCap="round"
  c.strokeStyle="#00193388";c.lineWidth=stream?2.5:3;c.stroke(path)
  c.strokeStyle="#ffffffdf";c.lineWidth=stream?1:1.4;c.stroke(path)
  c.restore()
 }
}
