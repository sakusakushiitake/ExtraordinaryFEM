// Uniform bucket grid over the (r, z) bounding box for O(1) expected point location.
// Built once per mesh in O(N_tri); each query visits one bucket (~2-4 triangles).
import type {Mesh} from "./types"

export type Hit={tri:number,a:number,b:number,c:number,wa:number,wb:number,wc:number}

export class SpatialIndex{
 nx=1
 ny=1
 private x0=0
 private y0=0
 private sx=1
 private sy=1
 private start=new Int32Array(1)
 private items=new Int32Array(0)
 constructor(private mesh:Mesh){
  // Start fine (two buckets per triangle) and coarsen while strongly graded
  // meshes would make large triangles overlap too many buckets.
  const m=mesh.elements
  for(let cells=Math.max(1,2*m);;cells=Math.floor(cells/4)){
   if(this.build(cells,cells>64?12*m+4096:Infinity))break
  }
 }
 private build(cells:number,limit:number){
  const {xmin,xmax,zmin,zmax}=this.mesh.bounds,m=this.mesh.elements
  const w=Math.max(xmax-xmin,1e-12),h=Math.max(zmax-zmin,1e-12)
  cells=Math.min(1<<21,cells)
  this.nx=Math.max(1,Math.min(4096,Math.round(Math.sqrt(cells*w/h))))
  this.ny=Math.max(1,Math.min(4096,Math.round(cells/this.nx)))
  this.x0=xmin;this.y0=zmin;this.sx=this.nx/w;this.sy=this.ny/h
  const {xy,tri}=this.mesh,count=new Int32Array(this.nx*this.ny+1)
  const span=new Int32Array(4*m)
  let total=0
  for(let e=0;e<m;e++){
   const a=2*tri[3*e],b=2*tri[3*e+1],c=2*tri[3*e+2]
   const i0=span[4*e]=this.ix(Math.min(xy[a],xy[b],xy[c])),i1=span[4*e+1]=this.ix(Math.max(xy[a],xy[b],xy[c]))
   const j0=span[4*e+2]=this.iy(Math.min(xy[a+1],xy[b+1],xy[c+1])),j1=span[4*e+3]=this.iy(Math.max(xy[a+1],xy[b+1],xy[c+1]))
   total+=(i1-i0+1)*(j1-j0+1)
   if(total>limit)return false
   for(let j=j0;j<=j1;j++)for(let i=i0;i<=i1;i++)count[j*this.nx+i+1]++
  }
  for(let k=1;k<count.length;k++)count[k]+=count[k-1]
  this.start=count
  this.items=new Int32Array(total)
  const fill=count.slice(0,-1)
  for(let e=0;e<m;e++){
   for(let j=span[4*e+2];j<=span[4*e+3];j++)for(let i=span[4*e];i<=span[4*e+1];i++)this.items[fill[j*this.nx+i]++]=e
  }
  return true
 }
 private ix(x:number){return Math.max(0,Math.min(this.nx-1,Math.floor((x-this.x0)*this.sx)))}
 private iy(y:number){return Math.max(0,Math.min(this.ny-1,Math.floor((y-this.y0)*this.sy)))}

 // First triangle containing (r, z) that passes the optional filter, with
 // barycentric weights for its three nodes. Undefined outside the mesh.
 locate(r:number,z:number,accept?:(tri:number)=>boolean):Hit|undefined{
  const {xmin,xmax,zmin,zmax}=this.mesh.bounds
  if(!(r>=xmin&&r<=xmax&&z>=zmin&&z<=zmax))return undefined
  const k=this.iy(z)*this.nx+this.ix(r),{xy,tri}=this.mesh
  for(let p=this.start[k];p<this.start[k+1];p++){
   const e=this.items[p],a=tri[3*e],b=tri[3*e+1],c=tri[3*e+2]
   const ax=xy[2*a],ay=xy[2*a+1],bx=xy[2*b],by=xy[2*b+1],cx=xy[2*c],cy=xy[2*c+1]
   if(r<Math.min(ax,bx,cx)||r>Math.max(ax,bx,cx)||z<Math.min(ay,by,cy)||z>Math.max(ay,by,cy))continue
   const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
   if(!det)continue
   const s=((by-cy)*(r-cx)+(cx-bx)*(z-cy))/det,t=((cy-ay)*(r-cx)+(ax-cx)*(z-cy))/det
   if(s<0||t<0||s+t>1)continue
   if(accept&&!accept(e))continue
   return {tri:e,a,b,c,wa:s,wb:t,wc:1-s-t}
  }
  return undefined
 }
}

const cache=new WeakMap<Mesh,SpatialIndex>()
export function spatialIndex(mesh:Mesh){
 let index=cache.get(mesh)
 if(!index){index=new SpatialIndex(mesh);cache.set(mesh,index)}
 return index
}
