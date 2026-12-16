// Independent H(curl) discretization for port / interface convergence checks.
// Unknowns are line integrals of E in the meridional plane. The production
// TM formulation instead solves directly for H_phi on vertices.
#include "fields.hpp"
#include <mfem.hpp>
#include <mutex>
namespace ef {
Output mfem_reference(const Mesh&m,const Values&p,const Media&media){
    static std::mutex mfem_lock; std::lock_guard lock(mfem_lock);
    using namespace mfem;
    ef::Output o;
    double w=2*pi*get(p,"frequency"), k=w/c0, power=get(p,"power",1);
    int drive=get(p,"drive",0)==0?Inner:Outer;
    require(w>0 && power>0,"Edge reference requires positive power and frequency");
    mfem::Mesh mesh(2,m.n,(int)m.tri.size(),0,2);
    for(auto pt:m.x)mesh.AddVertex(pt.data());
    for(auto &t:m.tri)mesh.AddTriangle(t.v.data(),t.mat+1);
    mesh.FinalizeTriMesh(1,0,true);
    ND_FECollection fec(1,2);FiniteElementSpace space(&mesh,&fec);
    int n=space.GetNDofs();
    std::vector<std::pair<int,int>> graph;
    mfem::Array<int> dofs;
    auto id=[](int j){return j>=0?j:-1-j;};
    auto sign=[](int j){return j>=0?1.:-1.;};
    for(int e=0;e<mesh.GetNE();++e){
        space.GetElementDofs(e,dofs);
        for(int j=0;j<3;++j)graph.push_back({id(dofs[j]),id(dofs[(j+1)%3])});
    }
    Pattern pattern(n,graph);Sym<C> A(pattern);
    DenseMatrix v(3,2),rot(3,1);Vector pt(2);
    auto &rule=IntRules.Get(Geometry::TRIANGLE,4);
    for(int e=0;e<mesh.GetNE();++e){
        auto &d=media[mesh.GetAttribute(e)-1];
        auto *tr=mesh.GetElementTransformation(e);auto *fe=space.GetFE(e);
        space.GetElementDofs(e,dofs);
        C eps=d.er*C(1,-d.tanD)+d.sigma/(I*(w*eps0));
        for(int l=0;l<rule.GetNPoints();++l){
            auto &ip=rule.IntPoint(l); tr->SetIntPoint(&ip);tr->Transform(ip,pt);
            fe->CalcVShape(*tr,v);fe->CalcPhysCurlShape(*tr,rot);
            double weight=2*pi*pt[0]*ip.weight*tr->Weight();
            for(int j=0;j<3;++j)for(int h=j;h<3;++h)
                A(id(dofs[j]),id(dofs[h]))+=weight*sign(dofs[j])*sign(dofs[h])*
                  (rot(j,0)*rot(h,0)/d.mur-k*k*eps*(v(j,0)*v(h,0)+v(j,1)*v(h,1)));
        }
    }
    std::map<std::pair<int,int>,int> edges;
    mfem::Array<int> ends;
    for(int e=0;e<mesh.GetNEdges();++e){
        mesh.GetEdgeVertices(e,ends);space.GetEdgeDofs(e,dofs);
        edges[std::minmax(ends[0],ends[1])]=dofs[0];
    }
    Int essential(n),input(n);
    CVec rhs(n);Vec tangential(n),mass(n);
    double norm=0;
    for(auto &b:m.bd){
        if(b.tag==Axis || b.tag==Interface || b.tag==Insulator)continue;
        auto pair=std::minmax(b.a,b.b);
        int j=edges.at(pair),i=id(j);
        if(b.tag!=Inner && b.tag!=Outer){essential[i]=1;continue;}
        double r=.5*(m.x[b.a][0]+m.x[b.b][0]);
        mass[i]=b.area/sq(b.length);
        A(i,i)+=I*k*mass[i];
        if(b.tag==drive){
            input[i]=1;
            tangential[i]=-sign(j)*(m.x[pair.second][0]-m.x[pair.first][0])/r;
            norm+=mass[i]*sq(tangential[i])/(2*eta);
        }
    }
    require(norm>0,"Edge reference requires horizontal annular input");
    for(int i=0;i<n;++i){tangential[i]*=std::sqrt(power/norm);rhs[i]=2.*I*k*mass[i]*tangential[i];}
    A.dirichlet(essential,CVec(n),rhs);A.factor();auto u=A.solve(rhs);
    o.stats["incident"]=power;C reflection=0.;
    for(int i=0;i<n;++i)if(mass[i]){
        C reflected=u[i]-tangential[i];
        o.stats[input[i]?"reflected":"transmitted"]+=mass[i]*std::norm(reflected)/(2*eta);
        reflection+=mass[i]*reflected*tangential[i]/(2*eta*power);
    }
    o.scalar(drive==Inner?"s11":"s22",reflection);
    for(int e=0;e<mesh.GetNE();++e){
        auto *tr=mesh.GetElementTransformation(e);auto *fe=space.GetFE(e);
        auto &d=media[mesh.GetAttribute(e)-1];
        space.GetElementDofs(e,dofs);double integrated=0.;
        for(int l=0;l<rule.GetNPoints();++l){
            auto &ip=rule.IntPoint(l);tr->SetIntPoint(&ip);tr->Transform(ip,pt);fe->CalcVShape(*tr,v);
            C er=0.,ez=0.;
            for(int j=0;j<3;++j){C f=sign(dofs[j])*u[id(dofs[j])];er+=f*v(j,0);ez+=f*v(j,1);}
            integrated+=pi*pt[0]*ip.weight*tr->Weight()*(std::norm(er)+std::norm(ez));
        }
        o.cells["E_rms"].push_back(std::sqrt(integrated/m.tri[e].vol));
        o.stats["conductor_loss"]+=integrated*d.sigma;
        o.stats["dielectric_loss"]+=integrated*w*eps0*d.er*d.tanD;
    }
    o.stats["em_error"]=1.-(o.stats["reflected"]+o.stats["transmitted"]+o.stats["dielectric_loss"]+o.stats["conductor_loss"])/power;
    return o;
}
} // namespace ef
