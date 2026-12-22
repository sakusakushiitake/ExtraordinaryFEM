// Field raster for the 2D cross-section.
//
// GPU path (WebGL2): the mesh is uploaded once — node coordinates as an RG32F
// texture, the triangle index array (Uint32) as an integer vertex attribute and
// the material as an R32F texture. A field switch uploads one R32F texture with
// the Float32Array values (nodal or per cell). Colormap lookup (1024×1 RGBA),
// linear/log scaling, pan/zoom and the ±r mirror all run in the shaders.
// Hit testing and overlays live elsewhere, so hovering never touches the GPU.
//
// CPU path: identical pixel-centre rasterization on a 2D canvas, used whenever
// WebGL2 is unavailable (headless software browsers, blocked drivers).
import {normalize,type Mesh} from "./types"

export type View={width:number,height:number,dpr:number,k:number,x0:number,y0:number,mirror:boolean}
export type Paint={values?:ArrayLike<number>,cell:boolean,gasOnly:boolean,plain:boolean,min:number,max:number,log:boolean,constant?:boolean,wire?:boolean}
export interface FieldRenderer{
 readonly kind:"webgl2"|"canvas2d"
 readonly adapter?:string
 setMesh(mesh:Mesh):void
 setField(values:ArrayLike<number>|undefined):void
 render(view:View,paint:Paint):void
 dispose():void
}

export const materialColors=[[36,66,97],[81,119,156],[50,78,112],[204,129,64],[134,106,180]]

const vertex=`#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location=0) in uint a_node;
uniform sampler2D u_xy;
uniform sampler2D u_value;
uniform sampler2D u_material;
uniform int u_width;
uniform int u_cell;
uniform vec2 u_size;
uniform vec2 u_origin;
uniform float u_k;
uniform float u_sign;
out float v_value;
flat out int v_material;
ivec2 at(int i){return ivec2(i%u_width,i/u_width);}
void main(){
 int node=int(a_node),tri=gl_VertexID/3;
 vec2 p=texelFetch(u_xy,at(node),0).xy;
 v_value=texelFetch(u_value,at(u_cell==1?tri:node),0).r;
 v_material=int(texelFetch(u_material,at(tri),0).r+.5);
 vec2 s=vec2(u_origin.x+u_sign*p.x*u_k,u_origin.y-p.y*u_k);
 gl_Position=vec4(s.x/u_size.x*2.-1.,1.-s.y/u_size.y*2.,0.,1.);
}`
const fragment=`#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
in float v_value;
flat in int v_material;
uniform sampler2D u_colormap;
uniform int u_mode;
uniform int u_log;
uniform int u_constant;
uniform float u_min;
uniform float u_max;
uniform vec3 u_mats[5];
out vec4 color;
void main(){
 if(u_mode==0||(u_mode==2&&v_material!=0)){color=vec4(u_mats[v_material%5],1.);return;}
 // A constant field or a span lost to float32 rounding maps to mid-scale, not NaN.
 float lo=u_log==1?log(u_min):u_min,hi=u_log==1?log(u_max):u_max,span=hi-lo;
 float t=.5;
 if(u_constant==0&&span>0.){
  t=((u_log==1?log(max(u_min,v_value)):v_value)-lo)/span;
  if(!(t==t))t=.5;
 }
 color=vec4(texelFetch(u_colormap,ivec2(int(floor(1023.*clamp(t,0.,1.)+.5)),0),0).rgb,1.);
}`
const wireVertex=`#version 300 es
precision highp float;
precision highp int;
precision highp sampler2D;
layout(location=0) in uint a_node;
uniform sampler2D u_xy;
uniform int u_width;
uniform vec2 u_size;
uniform vec2 u_origin;
uniform float u_k;
uniform float u_sign;
ivec2 at(int i){return ivec2(i%u_width,i/u_width);}
void main(){
 vec2 p=texelFetch(u_xy,at(int(a_node)),0).xy;
 vec2 s=vec2(u_origin.x+u_sign*p.x*u_k,u_origin.y-p.y*u_k);
 gl_Position=vec4(s.x/u_size.x*2.-1.,1.-s.y/u_size.y*2.,0.,1.);
}`
const wireFragment=`#version 300 es
precision highp float;
uniform vec4 u_color;
out vec4 color;
void main(){color=u_color;}`

// Deduplicate undirected mesh edges once per mesh load so wireframe rendering
// draws each interior edge once via GPU gl.LINES instead of 3x per triangle on CPU.
function buildEdges(mesh:Mesh){
 const {tri,elements}=mesh
 if(!elements)return new Uint32Array(0)
 let cap=16
 while(cap<elements*4)cap<<=1
 const mask=cap-1
 const ka=new Int32Array(cap).fill(-1),kb=new Int32Array(cap)
 const out=new Uint32Array(elements*6)
 let count=0
 const add=(u:number,v:number)=>{
  const a=u<v?u:v,b=u<v?v:u
  let h=(Math.imul(a,2654435761)^Math.imul(b,2246822519))&mask
  while(true){
   const cur=ka[h]
   if(cur===-1){ka[h]=a;kb[h]=b;out[count++]=a;out[count++]=b;return}
   if(cur===a&&kb[h]===b)return
   h=(h+1)&mask
  }
 }
 for(let e=0;e<elements;e++){
  const a=tri[3*e],b=tri[3*e+1],c=tri[3*e+2]
  add(a,b);add(b,c);add(c,a)
 }
 return out.subarray(0,count)
}

function compile(gl:WebGL2RenderingContext,type:number,source:string){
 const shader=gl.createShader(type)!
 gl.shaderSource(shader,source);gl.compileShader(shader)
 if(!gl.getShaderParameter(shader,gl.COMPILE_STATUS)&&!gl.isContextLost())throw new Error(gl.getShaderInfoLog(shader)||"shader")
 return shader
}

class GLRenderer implements FieldRenderer{
 readonly kind="webgl2"
 readonly adapter:string|undefined
 private program:WebGLProgram
 private wireProgram:WebGLProgram
 private vao:WebGLVertexArrayObject
 private wireVao:WebGLVertexArrayObject
 private indices:WebGLBuffer
 private wireIndices:WebGLBuffer
 private xy:WebGLTexture
 private material:WebGLTexture
 private value:WebGLTexture
 private colormap:WebGLTexture
 private width:number
 private count=0
 private wireCount=0
 private loc:Record<string,WebGLUniformLocation|null>={}
 private wloc:Record<string,WebGLUniformLocation|null>={}
 constructor(private canvas:HTMLCanvasElement,private gl:WebGL2RenderingContext,palette:number[][]){
  try{
   const ext=gl.getExtension("WEBGL_debug_renderer_info")
   this.adapter=ext?String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL)||""):String(gl.getParameter(gl.RENDERER)||"")
  }catch{this.adapter=undefined}
  const program=this.program=gl.createProgram()!
  gl.attachShader(program,compile(gl,gl.VERTEX_SHADER,vertex))
  gl.attachShader(program,compile(gl,gl.FRAGMENT_SHADER,fragment))
  gl.linkProgram(program)
  if(!gl.getProgramParameter(program,gl.LINK_STATUS)&&!gl.isContextLost())throw new Error(gl.getProgramInfoLog(program)||"link")
  for(const name of ["u_xy","u_value","u_material","u_width","u_cell","u_size","u_origin","u_k","u_sign","u_colormap","u_mode","u_log","u_constant","u_min","u_max","u_mats"])
   this.loc[name]=gl.getUniformLocation(program,name)
  const wireProgram=this.wireProgram=gl.createProgram()!
  gl.attachShader(wireProgram,compile(gl,gl.VERTEX_SHADER,wireVertex))
  gl.attachShader(wireProgram,compile(gl,gl.FRAGMENT_SHADER,wireFragment))
  gl.linkProgram(wireProgram)
  if(!gl.getProgramParameter(wireProgram,gl.LINK_STATUS)&&!gl.isContextLost())throw new Error(gl.getProgramInfoLog(wireProgram)||"wire link")
  for(const name of ["u_xy","u_width","u_size","u_origin","u_k","u_sign","u_color"])
   this.wloc[name]=gl.getUniformLocation(wireProgram,name)
  this.width=Math.min(4096,gl.getParameter(gl.MAX_TEXTURE_SIZE) as number)
  this.vao=gl.createVertexArray()!
  this.indices=gl.createBuffer()!
  gl.bindVertexArray(this.vao)
  gl.bindBuffer(gl.ARRAY_BUFFER,this.indices)
  gl.enableVertexAttribArray(0)
  gl.vertexAttribIPointer(0,1,gl.UNSIGNED_INT,0,0)
  this.wireVao=gl.createVertexArray()!
  this.wireIndices=gl.createBuffer()!
  gl.bindVertexArray(this.wireVao)
  gl.bindBuffer(gl.ARRAY_BUFFER,this.wireIndices)
  gl.enableVertexAttribArray(0)
  gl.vertexAttribIPointer(0,1,gl.UNSIGNED_INT,0,0)
  gl.bindVertexArray(null)
  this.xy=this.texture();this.material=this.texture();this.value=this.texture();this.colormap=this.texture()
  const rgba=new Uint8Array(1024*4)
  palette.forEach((c,i)=>{rgba.set(c,4*i);rgba[4*i+3]=255})
  gl.bindTexture(gl.TEXTURE_2D,this.colormap)
  gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA8,1024,1,0,gl.RGBA,gl.UNSIGNED_BYTE,rgba)
  this.upload(this.value,new Float32Array(1),1)
 }
 private texture(){
  const gl=this.gl,t=gl.createTexture()!
  gl.bindTexture(gl.TEXTURE_2D,t)
  for(const p of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER])gl.texParameteri(gl.TEXTURE_2D,p,gl.NEAREST)
  for(const p of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T])gl.texParameteri(gl.TEXTURE_2D,p,gl.CLAMP_TO_EDGE)
  return t
 }
 // Row-major texel layout: element i lives at (i % width, i / width).
 private upload(texture:WebGLTexture,data:ArrayLike<number>,channels:1|2){
  const gl=this.gl,items=Math.max(1,data.length/channels)
  const w=Math.min(this.width,items),h=Math.ceil(items/w)
  let texels:Float32Array
  if(data instanceof Float32Array&&data.length===w*h*channels)texels=data
  else{texels=new Float32Array(w*h*channels);texels.set(data as ArrayLike<number>)}
  gl.bindTexture(gl.TEXTURE_2D,texture)
  gl.pixelStorei(gl.UNPACK_ALIGNMENT,4)
  gl.texImage2D(gl.TEXTURE_2D,0,channels===2?gl.RG32F:gl.R32F,w,h,0,channels===2?gl.RG:gl.RED,gl.FLOAT,texels)
 }
 setMesh(mesh:Mesh){
  const gl=this.gl
  this.upload(this.xy,mesh.xy,2)
  this.upload(this.material,Float32Array.from(mesh.material),1)
  gl.bindBuffer(gl.ARRAY_BUFFER,this.indices)
  gl.bufferData(gl.ARRAY_BUFFER,mesh.tri,gl.STATIC_DRAW)
  this.count=mesh.tri.length
  const edges=buildEdges(mesh)
  gl.bindBuffer(gl.ARRAY_BUFFER,this.wireIndices)
  gl.bufferData(gl.ARRAY_BUFFER,edges,gl.STATIC_DRAW)
  this.wireCount=edges.length
 }
 setField(values:ArrayLike<number>|undefined){
  this.upload(this.value,values&&values.length?values:new Float32Array(1),1)
 }
 render(view:View,paint:Paint){
  const {canvas,gl}=this
  const w=Math.max(1,Math.floor(view.width*view.dpr)),h=Math.max(1,Math.floor(view.height*view.dpr))
  if(canvas.width!==w||canvas.height!==h){canvas.width=w;canvas.height=h}
  gl.viewport(0,0,w,h)
  gl.clearColor(0,0,0,0);gl.clear(gl.COLOR_BUFFER_BIT)
  if(!this.count||!(view.k>0)||!Number.isFinite(view.k))return
  gl.useProgram(this.program)
  gl.bindVertexArray(this.vao)
  const u=this.loc
  ;[this.xy,this.value,this.material,this.colormap].forEach((t,i)=>{gl.activeTexture(gl.TEXTURE0+i);gl.bindTexture(gl.TEXTURE_2D,t)})
  gl.uniform1i(u.u_xy,0);gl.uniform1i(u.u_value,1);gl.uniform1i(u.u_material,2);gl.uniform1i(u.u_colormap,3)
  gl.uniform1i(u.u_width,this.width)
  gl.uniform1i(u.u_cell,paint.cell?1:0)
  gl.uniform2f(u.u_size,view.width,view.height)
  gl.uniform2f(u.u_origin,view.x0,view.y0)
  gl.uniform1f(u.u_k,view.k)
  gl.uniform1i(u.u_mode,paint.plain||!paint.values?0:paint.gasOnly?2:1)
  gl.uniform1i(u.u_log,paint.log?1:0)
  gl.uniform1i(u.u_constant,paint.constant||!(paint.max>paint.min)?1:0)
  gl.uniform1f(u.u_min,paint.min);gl.uniform1f(u.u_max,paint.max)
  gl.uniform3fv(u.u_mats,materialColors.flat().map(v=>v/255))
  gl.disable(gl.BLEND)
  for(const sign of view.mirror?[1,-1]:[1]){
   gl.uniform1f(u.u_sign,sign)
   gl.drawArrays(gl.TRIANGLES,0,this.count)
  }
  if(paint.wire&&this.wireCount){
   const w=this.wloc
   gl.useProgram(this.wireProgram)
   gl.bindVertexArray(this.wireVao)
   gl.activeTexture(gl.TEXTURE0);gl.bindTexture(gl.TEXTURE_2D,this.xy)
   gl.uniform1i(w.u_xy,0)
   gl.uniform1i(w.u_width,this.width)
   gl.uniform2f(w.u_size,view.width,view.height)
   gl.uniform2f(w.u_origin,view.x0,view.y0)
   gl.uniform1f(w.u_k,view.k)
   // Premultiplied alpha for #bfdef5 at ~48% opacity over the field raster.
   gl.uniform4f(w.u_color,0.749*0.48,0.871*0.48,0.961*0.48,0.48)
   gl.enable(gl.BLEND)
   gl.blendFunc(gl.ONE,gl.ONE_MINUS_SRC_ALPHA)
   for(const sign of view.mirror?[1,-1]:[1]){
    gl.uniform1f(w.u_sign,sign)
    gl.drawArrays(gl.LINES,0,this.wireCount)
   }
   gl.disable(gl.BLEND)
  }
  gl.bindVertexArray(null)
 }
 dispose(){
  const gl=this.gl
  for(const t of [this.xy,this.material,this.value,this.colormap])gl.deleteTexture(t)
  gl.deleteBuffer(this.indices);gl.deleteBuffer(this.wireIndices)
  gl.deleteVertexArray(this.vao);gl.deleteVertexArray(this.wireVao)
  gl.deleteProgram(this.program);gl.deleteProgram(this.wireProgram)
 }
}

class CanvasRenderer implements FieldRenderer{
 readonly kind="canvas2d"
 private mesh?:Mesh
 private edges:Uint32Array=new Uint32Array(0)
 private values?:ArrayLike<number>
 constructor(private canvas:HTMLCanvasElement,private palette:number[][]){}
 setMesh(mesh:Mesh){this.mesh=mesh;this.edges=buildEdges(mesh)}
 setField(values:ArrayLike<number>|undefined){this.values=values}
 render(view:View,paint:Paint){
  const {canvas,palette}=this,m=this.mesh
  const w=canvas.width=Math.max(1,Math.floor(view.width*view.dpr)),h=canvas.height=Math.max(1,Math.floor(view.height*view.dpr))
  const c=canvas.getContext("2d")
  if(!c||!m||!(view.k>0)||!Number.isFinite(view.k))return
  const image=c.createImageData(w,h),pix=image.data,{xy,tri,material}=m
  const v=paint.plain?undefined:this.values,constant=!!paint.constant||!(paint.max>paint.min)
  const scale=(x:number)=>normalize(x,paint.min,paint.max,paint.log,constant)
  const color=(x:number)=>palette[Math.round(1023*Math.max(0,Math.min(1,scale(x))))]
  const sx=new Float32Array(m.nodes),sy=new Float32Array(m.nodes)
  for(const sign of view.mirror?[1,-1]:[1]){
   for(let i=0;i<m.nodes;i++){sx[i]=(view.x0+sign*xy[2*i]*view.k)*view.dpr;sy[i]=(view.y0-xy[2*i+1]*view.k)*view.dpr}
   for(let e=0;e<m.elements;e++){
    const a=tri[3*e],b=tri[3*e+1],d=tri[3*e+2]
    const ax=sx[a],ay=sy[a],bx=sx[b],by=sy[b],cx=sx[d],cy=sy[d]
    const det=(by-cy)*(ax-cx)+(cx-bx)*(ay-cy)
    const x1=Math.max(0,Math.floor(Math.min(ax,bx,cx))),x2=Math.min(w-1,Math.ceil(Math.max(ax,bx,cx)))
    const y1=Math.max(0,Math.floor(Math.min(ay,by,cy))),y2=Math.min(h-1,Math.ceil(Math.max(ay,by,cy)))
    const mat=material[e],field=(paint.gasOnly&&mat!==0)?undefined:v
    let rgb=field&&paint.cell?color(field[e]):materialColors[mat%materialColors.length]
    for(let y=y1;y<=y2;y++)for(let x=x1;x<=x2;x++){
     const s=((by-cy)*(x+.5-cx)+(cx-bx)*(y+.5-cy))/det
     const t=((cy-ay)*(x+.5-cx)+(ax-cx)*(y+.5-cy))/det
     if(s<-.0001||t<-.0001||s+t>1.0001)continue
     if(field&&!paint.cell)rgb=color(s*field[a]+t*field[b]+(1-s-t)*field[d])
     const p=(w*y+x)*4
     pix[p]=rgb[0];pix[p+1]=rgb[1];pix[p+2]=rgb[2];pix[p+3]=255
    }
   }
  }
  c.putImageData(image,0,0)
  if(paint.wire&&this.edges.length){
   c.strokeStyle="#bfdef57a";c.lineWidth=Math.max(.55,.55*view.dpr);c.beginPath()
   for(const sign of view.mirror?[1,-1]:[1]){
    for(let i=0;i<m.nodes;i++){sx[i]=(view.x0+sign*xy[2*i]*view.k)*view.dpr;sy[i]=(view.y0-xy[2*i+1]*view.k)*view.dpr}
    for(let i=0;i<this.edges.length;i+=2){
     const a=this.edges[i],b=this.edges[i+1]
     c.moveTo(sx[a],sy[a]);c.lineTo(sx[b],sy[b])
    }
   }
   c.stroke()
  }
 }
 dispose(){}
}

// Prefer WebGL2. Without a context the CPU raster draws on the same canvas.
// If a context exists but initialization fails, return null: that canvas can
// no longer provide a 2D context, so the caller remounts a fresh canvas with
// allowGPU=false. Set localStorage "efem-renderer" to "cpu" to force the fallback.
export function createRenderer(canvas:HTMLCanvasElement,palette:number[][],allowGPU=true):FieldRenderer|null{
 let forced=""
 try{forced=localStorage.getItem("efem-renderer")||""}catch{/* storage disabled */}
 if(allowGPU&&forced!=="cpu"){
  let gl:WebGL2RenderingContext|null=null
  try{gl=canvas.getContext("webgl2",{antialias:true,alpha:true,premultipliedAlpha:true,preserveDrawingBuffer:false,powerPreference:"high-performance"})}catch{gl=null}
  if(gl){
   try{return new GLRenderer(canvas,gl,palette)}
   catch(e){console.warn("WebGL2 initialization failed, using the CPU renderer",e);return null}
  }
 }
 return new CanvasRenderer(canvas,palette)
}
