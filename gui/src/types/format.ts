// Number formatting for the panels.
export function fmt(x:number|undefined,digits=3){
 if(x==null||!Number.isFinite(x))return "—"
 if(x===0)return "0"
 if(Math.abs(x)<.001||Math.abs(x)>=1e5)return x.toExponential(digits-1).replace("e+","e")
 return Number(x.toPrecision(digits)).toLocaleString("en-US",{maximumFractionDigits:8})
}
export const pc=(x:number)=>x==null?"—":(x*100).toFixed(2)+"%"
// Utilization-type ratios: near 1 (|x − 1| < 1 %) or above 1 the value is shown
// with 8 decimals of percent, so 100.00000409 % is never rounded to 100.00 %.
export const precise=(x:number)=>Math.abs(x-1)<.01||x>1
export const ratioPc=(x:number|null|undefined)=>x==null||!Number.isFinite(x)?"—":(x*100).toFixed(precise(x)?8:2)+"%"
