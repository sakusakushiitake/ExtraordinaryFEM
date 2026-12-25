#pragma once
#include "electronegative.hpp"
#include "transport.hpp"

namespace ef::charged {
// Numeric values are the existing limiter_wall_tag diagnostics.
enum class PatchKind {none=0,wafer=1,grounded_wall=2,window=3,inlet=4,exhaust=5};

struct BoundaryPatch {
    int index; // Gas node for a nodal contribution, boundary point for quadrature.
    PatchKind kind;
    BoundaryKind electrical;
    double area;

    double& current_sum(double& grounded,double& dielectric)const{
        return electrical==BoundaryKind::dielectric?dielectric:grounded;
    }

    double current(double unit,double positive,double electron,double negative)const{
        return unit*area*(positive-electron-negative);
    }
};

// GeneralPlasma combines all conducting areas, including the ports, before
// evaluating the wall law. Keep the original subtraction even at corners.
inline double nodal_area(const Gas& g,int i,BoundaryKind kind){
    return kind==BoundaryKind::dielectric?g.window[i]:g.wall[i]-g.window[i];
}

inline PatchKind primary_patch(const Gas& g,int i){
    if(g.wafer[i]>0)return PatchKind::wafer;
    if(g.ground[i]>0)return PatchKind::grounded_wall;
    if(g.window[i]>0)return PatchKind::window;
    if(g.inlet[i]>0)return PatchKind::inlet;
    if(g.exit[i]>0)return PatchKind::exhaust;
    return PatchKind::none;
}

inline bool mixed_boundary(const Gas& g,int i){
    int faces=0;
    for(double area:{g.wafer[i],g.ground[i],g.window[i],g.inlet[i],g.exit[i]})
        faces+=area>0.;
    return faces>=2;
}

// The grounded contribution represents the aggregate, not a single facet.
inline BoundaryPatch nodal_patch(const Gas& g,int i,BoundaryKind kind){
    return {i,kind==BoundaryKind::dielectric?PatchKind::window:PatchKind::grounded_wall,
            kind,nodal_area(g,i,kind)};
}

// R1 supplies only depositing/passive walls here. Its surface batch has
// already excluded both open ports and normalized insulators to Interface.
inline BoundaryPatch quadrature_patch(int index,int tag,double area){
    PatchKind patch=tag==Wafer?PatchKind::wafer:tag==Interface?PatchKind::window:
                    tag==Inlet?PatchKind::inlet:tag==Exhaust?PatchKind::exhaust:PatchKind::grounded_wall;
    return {index,patch,tag==Interface?BoundaryKind::dielectric:BoundaryKind::grounded,area};
}
} // namespace ef::charged
