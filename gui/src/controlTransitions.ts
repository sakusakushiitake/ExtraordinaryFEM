// Pure parameter transitions of the physics panel (Controls.tsx). No DOM, React
// or module imports, so tests/test_control_transitions.py can compile this file
// alone and check every produced model against the Python schema.
// R1 defaults are passed in (controlWidgets.tsx owns them) instead of copied.

export type Params=Record<string,any>
export type Defaults=Record<string,unknown>

// Modes with coupled gas transport, vibration and ion transport options.
export const COUPLED_MODES:readonly string[]=["swp","icp","ccp"]

/** Current value of an R1 control, or its schema default while omitted. */
export function r1Value(p:Params,defaults:Defaults,k:string){
 return p[k]??defaults[k]
}

/** Merge a parameter change and reset the settings it invalidates. */
export function applyParameterUpdate(p:Params,v:Params):Params{
 const uncoupled=!!v.mode&&!COUPLED_MODES.includes(v.mode)
 return {...p,...v,
  ...(v.gas_heat===false?{electron_heat_fraction:0,temperature_jump_mfp:0}:{}),
  ...(uncoupled?{rate_model:"inlet",gas_model:"reservoir"}:{}),
  ...(uncoupled||v.gas&&!(v.gas.N2>0)||v.hybrid_iterations>0?
      {n2_rotation:"forward_only",kinetic_grid:"uniform",cold_rates:"auto",triplet_solver:"auto",n2_rotation_restart:true}:{}),
  ...(v.vibration_model==="transport"?{hybrid_iterations:0}:{}),
  ...(v.gas&&!(v.gas.N2>0)||uncoupled?{vibration_model:"off"}:{}),
  ...(v.vibration_model==="off"||v.gas&&!(v.gas.N2>0)||uncoupled?
      {vibration_vdf:"boltzmann",vv_heating:false}:{}),
  ...(v.vibration_model==="off"||v.vibration_vdf==="boltzmann"||v.gas&&!(v.gas.N2>0)||uncoupled?
      {vibration_pumping:"low",vibration_products:false}:{}),
  ...(v.transport_model==="ambipolar"||uncoupled?{ion_transport:"drift_diffusion"}:{}),
  ...(v.eedf==="maxwellian"||uncoupled?{coulomb:"off"}:{})}
}

/** The change requested by the analysis-mode selector. */
export function modeChangeUpdate(p:Params,mode:string):Params{
 return {mode,
  ...(!["swp","microwave"].includes(mode)?{microwave_reference:"incident",wave_pressure:0,pressure_poles:0,wave_refinements:0}:{}),
  ...(mode==="edge"?{matching:"off",wall_conductivity:0,ne_initial:0,inner_power_fraction:1}:
      COUPLED_MODES.includes(mode)&&!p.ne_initial?{ne_initial:1e17}:{})}
}

export function applyModeChange(p:Params,mode:string):Params{
 return applyParameterUpdate(p,modeChangeUpdate(p,mode))
}

/** The change for the SiH4 chemistry profile. r1_physical forces Chapman–Enskog
 *  and distinct cross sections (config.py); the reference profile rejects
 *  non-default silyl / abstraction parameters and the r1_physical-only settings. */
export function chemistryProfileUpdate(p:Params,profile:string,defaults:Defaults,physicalOnly:Params):Params{
 return profile==="r1_physical"?{chemistry_profile:profile,neutral_transport:"chapman_enskog",collision_profile:"distinct",binary_diffusion:2e-5}:
  {chemistry_profile:profile,abstraction_rate:"arthur_miles",silyl_sticking:.09,silyl_loss:.26,h2_plus_model:"qssa",...physicalOnly,
   ...(r1Value(p,defaults,"neutral_transport")==="maxwell_stefan"?{neutral_transport:"chapman_enskog"}:{})}
}

export function applyChemistryProfile(p:Params,profile:string,defaults:Defaults,physicalOnly:Params):Params{
 return applyParameterUpdate(p,chemistryProfileUpdate(p,profile,defaults,physicalOnly))
}
