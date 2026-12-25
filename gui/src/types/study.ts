// Jobs and parameter studies.
import type {Labels,Numbers} from "./common"
import type {BranchState,Metadata,Result} from "./result"
export type Job={id:string,state:string,kind:string,elapsed:number,created:number,checkpoint:boolean,peak_rss_bytes:number,error?:{message:string},progress?:{case:number,cases:number,iteration:number,metrics:Numbers}}
export type StudyCase={rotation_passed?:boolean,ar_n2_kinetics?:Metadata["ar_n2_kinetics"],scenario?:string,design?:number,wafer_full?:Record<string,Numbers>,excluded?:string[],path?:number,seed_nodes?:number,start?:{ne_initial?:number,seed_mesh?:number,reverse?:boolean},solution?:number,solutions?:number,continued_from?:number,cold_retry?:string,convergence?:Result['convergence'],index:number,parameters:Numbers,stats?:Numbers,error?:string,wafer?:Record<string,Numbers>,eligible:boolean,feasible?:boolean,value?:number}
export type Design={design:number,parameters:Numbers,indices:number[],objectives?:Numbers,limiting_case?:Numbers,score?:number,eligible:boolean,feasible:boolean,branch?:BranchState,branch_checked?:boolean,multiple_solutions?:boolean,diagnostics?:string[]}
export type Study={designs?:Design[],goals?:{metric:string,direction:string}[],pareto?:number[],best_design?:number|null,feasible_design_count?:number,solves?:number,multiple_solutions?:boolean,secants?:{axis:string,path:number,start:number,end:number,first:number,last:number,derivative:Numbers,elasticity:Numbers}[],cases:StudyCase[],best_index:number|null,eligible_count:number}
export const finalStates=["completed","cancelled","failed","memory_limit","timeout","interrupted"]
export const stateNames:Labels={completed:"完了",queued:"待機中",running:"計算中",cancelled:"停止",failed:"失敗",timeout:"時間超過",memory_limit:"メモリ超過",interrupted:"中断"}
