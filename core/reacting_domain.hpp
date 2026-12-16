#pragma once
#include "reaction_network.hpp"

namespace ef::chem {
// Surface quadrature is separate from plot nodes. Area already includes 2*pi*r.
struct SurfacePoint {
    int edge,patch,material;
    std::array<int,2> nodes;
    std::array<double,2> shape;
    Point center,normal;
    double area;
};
struct Face {
    int i,j,axis;
    Point center;
    double area,distance;
};
struct DomainGeometry {
    const Mesh& mesh;
    Vec volume;
    std::vector<Face> interior;
    std::vector<SurfacePoint> boundary;
    std::map<int,Vec> patch_area;
    int nr,nz;
    double dr,dz;
    // Mapped chambers use gas-local indices. mesh.node maps them to
    // global field nodes. The uniform C1 reference keeps its own MAC layout.
    DomainGeometry(const Mesh&,const Int& materials);
    explicit DomainGeometry(const Mesh&);
};
struct SpeciesLayout {
    Int neutral,charged,z,positive,negative,surface,solid;
    std::map<std::string,int> by_name;
    int ar=-1,hydrogen=-1,silane=-1,silyl=-1,silylene=-1,hydrogen_atom=-1,h2ion=-1,silicon=-1;
    int index(const std::string& id)const{
        auto pos=by_name.find(id);
        return pos==by_name.end()?-1:pos->second;
    }
    int electron=-1,carrier=-1;
    SpeciesLayout(const Network& net,const Vec& Y):z(net.invariants[net.nel]){
        for(int k=0;k<net.gas;++k){
            (z[k]?charged:neutral).push_back(k);
            if(z[k]==-1 && net.mass[k]==me)electron=k;
            if(z[k]>0)positive.push_back(k);
            if(z[k]<0 && k!=electron)negative.push_back(k);
            if(!z[k] && (carrier<0 || Y[k]>Y[carrier]))carrier=k;
        }
        for(int k=net.gas;k<net.n;++k)(k<net.gas+net.surf?surface:solid).push_back(k);
        for(int k=0;k<int(net.names.size());++k)by_name.emplace(net.names[k],k);
        ar=index("Ar");hydrogen=index("H2");silane=index("SiH4");
        silyl=index("SiH3");silylene=index("SiH2");hydrogen_atom=index("H");h2ion=index("H2_plus");
        for(int a=0;a<int(net.elements.size());++a)if(net.elements[a]=="Si")silicon=a;
        require(carrier>=0 && Y[carrier]>0,"Missing neutral carrier");
    }
};
struct CoupledState {
    Vec mass_fraction,Tg,velocity,pressure,mass_flow;
    Vec Te,phi,ne,coverage,film,wall_temperature;
};
struct ElectromagneticProvider {
    virtual ~ElectromagneticProvider()=default;
    virtual Vec absorbed_W_m3(const DomainGeometry&,const CoupledState&)const=0;
};
struct Flux {
    Vec total,diff;
    double correction;
};
// Positive charge_mass is a relative mass flow along the oriented face.
// Inputs include just the mobile neutrals. Correction acts on neutrals only.
inline double project_mass(const Vec& Y,const Vec& raw,double mdot,double charge_mass,Vec& diff,Vec& total){
    double sum=std::accumulate(raw.begin(),raw.end(),charge_mass);
    for(size_t k=0;k<Y.size();++k)diff[k]=raw[k]-Y[k]*sum;
    int c=int(std::max_element(Y.begin(),Y.end())-Y.begin());
    diff[c]-=std::accumulate(diff.begin(),diff.end(),charge_mass);
    for(size_t k=0;k<Y.size();++k)total[k]=mdot*Y[k]+diff[k];
    return sum;
}
inline Flux corrected_flux(const Vec& Y,const Vec& raw,double mdot,double charge_mass){
    Flux f{Vec(Y.size()),Vec(Y.size()),0.};
    f.correction=project_mass(Y,raw,mdot,charge_mass,f.diff,f.total);
    return f;
}

template<class Add>
void scatter_wall(const SurfacePoint& p,double derivative,Add add){
    for(int a=0;a<2;++a)for(int b=0;b<2;++b)
        add(p.nodes[a],p.nodes[b],p.area*p.shape[a]*p.shape[b]*derivative);
}

Fields reacting_flow_2d(const Mesh&,const std::vector<Network>&,const Values&,const Fields&,const Int&);
Fields diffusion_mms(int n);
} // namespace ef::chem
