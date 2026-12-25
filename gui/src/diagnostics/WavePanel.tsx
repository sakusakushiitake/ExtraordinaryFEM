// Electromagnetic grid levels of the waves tab.
import {WaveComparison} from "../WaveComparison"
import type {WaveComparisonResult} from "../WaveComparison"
import type {ProbeProps} from "../Probe"
import {fmt,pc} from "../types"
import type {Result} from "../types"
type Levels=Record<string,number[]>
// Frozen-load electromagnetic grid levels (waves tab). The selections live in LowerPanel.
export function WavePanel({res,probe,busy,submit,waveStudy,levels,L,closure,CW,priority,setPriority,focusEnabled,levelsData}:{
 res:Result,probe:ProbeProps,busy:boolean,submit:(path:string,spec:any)=>void,waveStudy:WaveComparisonResult|null,
 levels:number,L:(x:number)=>void,closure:string,CW:(x:string)=>void,priority:number,setPriority:(x:number)=>void,
 focusEnabled:boolean,levelsData:Levels}){
 return <div className="ledger waveLevels">
    {res.mode==="swp"&&<WaveComparison study={waveStudy} id={probe.id} which={probe.which} result={res} busy={busy} submit={submit} key={probe.id+"-"+probe.which}/>}
    <div className="flex waveActions">
    <label>追加の分割段数 <select aria-label="追加の分割段数" value={levels} onChange={e=>{L(+e.target.value);setPriority(Math.min(priority,+e.target.value))}}>{Array.from({length:9},(_,j)=><option key={j}>{j}</option>)}</select></label>
    <label>電子応答 <select aria-label="固定負荷の応答" value={closure} onChange={e=>CW(e.target.value)}>{Object.entries({keep:"元の設定",cold:"局所",thermal:"圧力 γ = 3",p4:"運動論 4 極",p8:"運動論 8 極",p10:"運動論 10 極"}).map(([k,v])=><option key={k} value={k}>{v}</option>)}</select></label>
    {focusEnabled&&<label>終盤の縦波優先 <select aria-label="固定負荷で縦波を優先する段数" value={priority} onChange={e=>setPriority(+e.target.value)}>
     {Array.from({length:levels+1},(_,j)=><option value={j} key={j}>{j===0?"なし":j+" 段"}</option>)}</select></label>}
    <button disabled={busy} className="border" onClick={()=>submit("results/"+probe.id+"/wave"+(probe.which==null?"":"?case="+probe.which),{
      wave_pressure_levels:focusEnabled?priority:0,
      additional_levels:levels,...(closure==="keep"?{}:{wave_pressure:closure==="cold"?0:3,pressure_poles:closure.startsWith("p")?+closure.slice(1):0})
    })}>固定負荷で電磁場を開く</button>
    </div>
    <p>プラズマ分布を固定し、指定した電磁場格子で解きます。分割段数が 0 の場合も、元の電磁場の細分化履歴を再現します。</p>
    {res.metadata.frozen_wave&&<p>固定負荷の計算です。電子輸送、シース、反応系は元の状態を使用しています。</p>}
    {levelsData.wave_level_nodes&&<>
    <p>電磁場の格子だけを分割しました。{res.mode==="swp"?"電子・イオン輸送は各段階で再計算しています。":"プラズマ負荷は固定です。"}
     {res.metadata.frozen_wave?"最終段の電磁場格子上で表示します。":"節点場は輸送格子上で表示し、吸収電力は体積積分を保って戻します。"}</p>
    <table><thead><tr><th>段</th>{levelsData.wave_level_pressure_focus&&<th>分割方法</th>}<th>節点</th><th>吸収 W</th><th>変化</th><th>反射 W</th>{levelsData.wave_level_phase_mixing_W&&<th>位相混合 W</th>}
     {levelsData.wave_level_pressure_coarse_fraction&&<><th title="縦波の1波長あたり10要素未満の吸収割合">解像不足</th><th>最大変調</th></>}
     <th>線形残差</th></tr></thead>
    <tbody>{levelsData.wave_level_nodes.map((n,i)=>{
     const d=levelsData,a=d.wave_level_absorbed[i],b=d.wave_level_absorbed[i-1]
     return <tr key={i}><td>{i}</td>{d.wave_level_pressure_focus&&<td>{!i?"初期":d.wave_level_pressure_focus[i-1]?"縦波優先":"通常"}</td>}<td>{n.toLocaleString()}</td><td>{fmt(a,6)}</td>
      <td>{i&&a?pc(Math.abs(1-b/a)):"—"}</td><td>{fmt(d.wave_level_reflected[i],6)}</td>{d.wave_level_phase_mixing_W&&<td>{fmt(d.wave_level_phase_mixing_W[i],5)}</td>}
      {d.wave_level_pressure_coarse_fraction&&<><td>{pc(d.wave_level_pressure_coarse_fraction[i])}</td>
        <td>{pc(d.wave_level_wave_modulation_max[i])}</td></>}
      <td>{fmt(d.wave_level_linear_residual[i])}</td></tr>
    })}</tbody></table>
    <p>吸収の変化は直前の格子との差を現在の吸収で割った値です。局所分布やプラズマ輸送の格子収束も別途確認してください。</p>
    </>}
  </div>
}
