// Local API access, downloads and error text.
export const errText=(e:unknown)=>e instanceof Error?e.message:String(e)
const token=new URLSearchParams(location.hash.slice(1)).get("token")||sessionStorage.getItem("efem-local")||""
if(token){sessionStorage.setItem("efem-local",token);history.replaceState({},document.title,location.pathname)}
export async function request(path:string,body?:unknown,method?:"DELETE"){
 const binary=body instanceof ArrayBuffer
 const response=await fetch("/v1/"+path,{method:method??(body===undefined?"GET":"POST"),headers:{Authorization:"Bearer "+token,"Content-Type":binary?"application/octet-stream":"application/json"},body:body===undefined?undefined:binary?body:JSON.stringify(body)})
 if(!response.ok){
  const d=await response.json().catch(()=>({detail:response.statusText}));const why=d.detail
  throw new Error(response.status===401?"ローカル認証が必要です。アプリの起動用リンクを使ってください。":Array.isArray(why)?why.map((x:any)=>x.loc.join(".")+" "+x.msg).join(" / "):String(why??"API error"))
 }
 return response
}
export async function api<T>(path:string,body?:unknown,method?:"DELETE"):Promise<T>{return (await request(path,body,method)).json()}
export function save(name:string,blob:Blob){
 const url=URL.createObjectURL(blob);const a=document.createElement("a")
 a.href=url;a.download=name;a.click();setTimeout(()=>URL.revokeObjectURL(url),30000)
}
export async function download(key:string,format:string,which?:number){
 const resp=await request("results/"+key+"/download?fmt="+format+(which==null?"":"&case="+which))
 save((which==null?"result":"case-"+which)+"."+format,await resp.blob())
}
