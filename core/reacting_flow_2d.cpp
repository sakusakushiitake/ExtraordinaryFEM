#include "conservation.hpp"
#include <Eigen/SparseLU>
#include <set>

namespace ef::chem {
DomainGeometry::DomainGeometry(const Mesh& m):mesh(m),volume(m.volumes),nr(0),nz(0),dr(0.),dz(0.){
    // A P1 meridian can be a staircase, e.g. around the pedestal.
    std::map<std::pair<int,int>,std::pair<int,double>> cells;
    std::set<double> radii,heights;
    for(int i:m.node){radii.insert(m.x[i][0]);heights.insert(m.x[i][1]);}
    nr=int(radii.size());nz=int(heights.size());
    require(nr>1 && nz>1,"Missing mapped gas domain");
    for(const auto& t:m.tri)if(!t.mat)for(int k=0;k<3;++k){
        int l=(k+1)%3,i=m.gas[t.v[k]],j=m.gas[t.v[l]];
        auto& [owner,w]=cells[std::minmax(i,j)];
        require(owner>=0,"Nonmanifold gas edge");
        owner=owner?-1:t.v[(k+2)%3]+1;
        w-=t.vol*(t.dr[k]*t.dr[l]+t.dz[k]*t.dz[l]);
    }
    for(auto& [edge,info]:cells){
        auto [i,j]=edge;
        auto a=m.x[m.node[i]],b=m.x[m.node[j]];
        bool radial=a[1]==b[1],axial=a[0]==b[0];
        require(info.second>=0.,"Negative gas transmissibility");
        if(!radial && !axial){
            require(info.second==0. && info.first==-1,"Nonorthogonal gas link");continue;
        }
        double dx=std::hypot(b[0]-a[0],b[1]-a[1]);
        require(info.second>0 && dx>0,"Zero mapped face");
        interior.push_back({i,j,radial?0:1,{.5*(a[0]+b[0]),.5*(a[1]+b[1])},dx*info.second,dx});
    }
    for(int k:{Wafer,Ground,Interface,Inlet,Exhaust,Axis})patch_area[k].resize(m.node.size());
    for(int e=0;e<int(m.bd.size());++e){
        auto& f=m.bd[e];
        int i=m.gas[f.a],j=m.gas[f.b];
        auto it=cells.find(std::minmax(i,j));
        if(i<0 || j<0 || it==cells.end())continue;
        int& owner=it->second.first;
        require(owner>0,"Boundary is not an exterior gas edge");
        auto a=m.x[f.a],b=m.x[f.b],inside=m.x[owner-1];
        owner=0;
        int tag=f.tag==Insulator?Interface:f.tag;
        require(patch_area.contains(tag),"Unsupported gas boundary tag");
        if(tag==Axis)continue;
        int k=a[0]==b[0]?0:1;
        Point normal{};normal[k]=a[k]>inside[k]?1.:-1.;
        for(double t:{.5-.5/std::sqrt(3.),.5+.5/std::sqrt(3.)}){
            Point x={(1.-t)*a[0]+t*b[0],(1.-t)*a[1]+t*b[1]};
            double area=pi*f.length*x[0];
            boundary.push_back({e,tag,tag==Wafer?0:tag==Interface?2:1,{i,j},{1.-t,t},x,normal,area});
            patch_area[tag][i]+=area*(1.-t);patch_area[tag][j]+=area*t;
        }
    }
    for(auto& [edge,v]:cells)require(v.first<=0,"Missing gas boundary tag");
}

DomainGeometry::DomainGeometry(const Mesh& m,const Int& materials):mesh(m),volume(m.n){
    require(int(materials.size())==int(m.bd.size()) && m.n==int(m.node.size()),"Invalid gas domain");
    std::set<double> r,z;
    for(auto x:m.x){r.insert(x[0]);z.insert(x[1]);}
    nr=int(r.size());nz=int(z.size());
    require(nr>=3 && nz>=3 && nr*nz==m.n && *r.begin()==0 && *z.begin()==0,"Nonorthogonal mesh");
    dr=*r.rbegin()/(nr-1);dz=*z.rbegin()/(nz-1);
    std::map<std::pair<int,int>,double> weights;
    std::map<std::pair<int,int>,int> use;
    for(auto& t:m.tri)for(int k=0;k<3;++k){
        int j=(k+1)%3;
        auto key=std::minmax(t.v[k],t.v[j]);
        ++use[key];
        weights[key]-=t.vol*(t.dr[k]*t.dr[j]+t.dz[k]*t.dz[j]);
    }
    for(auto& [pair,w]:weights){
        require(w>=0.,"Negative transmissibility");
        auto [a,b]=pair;
        require(b-a==nr || (b-a==1 && a/nr==b/nr) ||
              ((b-a==nr-1 || b-a==nr+1) && w==0.),"Nonorthogonal link");
    }
    for(int k=0;k<nz;++k)for(int j=0;j<nr;++j){
        int i=k*nr+j;
        require(std::abs(m.x[i][0]-j*dr)<dr*1.e-11 && std::abs(m.x[i][1]-k*dz)<dz*1.e-11,
                "Uniform orthogonal r-fast mesh required");
        // Revolved P1 mass-lumped annular area (including the axis).
        double annulus=pi*dr*dr*(j==0?1./3.:j==nr-1?j-1./3.:2.*j);
        double h=(k==0 || k==nz-1)?.5*dz:dz;
        volume[i]=annulus*h;
        if(j+1<nr)interior.push_back({i,i+1,0,{(j+.5)*dr,k*dz},2*pi*(j+.5)*dr*h,dr});
        if(k+1<nz)interior.push_back({i,i+nr,1,{j*dr,(k+.5)*dz},annulus,dz});
    }
    for(auto& f:interior)require(weights[{f.i,f.j}]>0.,"Absent or nonpositive mesh link");
    for(int k:{Wafer,Ground,Interface,Inlet,Exhaust,Axis})patch_area[k].resize(m.n);
    for(int e=0;e<int(m.bd.size());++e){
        auto& b=m.bd[e];
        require(patch_area.contains(b.tag) && use[std::minmax(b.a,b.b)]==1,"Invalid or repeated surface edge");
        use[std::minmax(b.a,b.b)]=0;
        auto a=m.x[b.a],c=m.x[b.b];
        Point normal{};
        if(a[0]==c[0])normal[0]=a[0]==0?-1.:1.;
        else if(a[1]==c[1])normal[1]=a[1]==0?-1.:1.;
        else throw std::invalid_argument("Nonorthogonal boundary");
        require((normal[0]==-1)==(b.tag==Axis),"Invalid axis tag");
        if(b.tag==Axis)continue;
        if(b.tag==Inlet || b.tag==Exhaust)require(normal[1]==1.,"Ports must be on the upper plane");
        for(double t:{.5-.5/std::sqrt(3.),.5+.5/std::sqrt(3.)}){
            Point x={(1-t)*a[0]+t*c[0],(1-t)*a[1]+t*c[1]};
            double area=pi*b.length*x[0];
            boundary.push_back({e,b.tag,materials[e],{b.a,b.b},{1-t,t},x,normal,area});
            patch_area[b.tag][b.a]+=area*(1-t);patch_area[b.tag][b.b]+=area*t;
        }
    }
    for(auto& [edge,count]:use)require(count==0 || count==2,"Incomplete boundary or non-manifold edge");
}


// Smooth equal-mass binary diffusion, unit cylinder. Impose both axial
// traces. The quadratic is a discrete identity; the sine tests convergence.
Fields diffusion_mms(int intervals){
    require(intervals>=4 && intervals<=128,"Invalid MMS grid");
    int l=intervals+1;
    std::vector<Point> x;
    std::vector<Tags> cells,edges;
    double h=1./intervals;
    for(int i=0;i<l*l;++i){
        int r=i%l,z=i/l;
        x.push_back({r*h,z*h});
        if(r<intervals && z<intervals){
            cells.push_back({i,i+1,i+l});cells.push_back({i+1,i+l+1,i+l});
        }
        if(r<intervals && (!z || z==intervals))edges.push_back({i,i+1,Ground});
        if(z<intervals && (!r || r==intervals))edges.push_back({i,i+l,r?Ground:Axis});
    }
    Mesh mesh(x,cells,Int(cells.size()),edges);
    DomainGeometry d(mesh,Int(edges.size()));
    std::vector<Eigen::Triplet<double>> J;
    using Vector=Eigen::VectorXd;
    Vector b=Vector::Zero(mesh.n),qres=Vector::Zero(mesh.n),exact(mesh.n);
    auto end=[&](int i){return i<l || i>=l*intervals;};
    for(int i=0;i<mesh.n;++i){
        double z=x[i][1];
        exact[i]=.25+.5*std::sin(pi*z);
        if(end(i)){J.emplace_back(i,i,1.);b[i]=exact[i];}
        else{b[i]=.5*pi*pi*std::sin(pi*z)*d.volume[i];qres[i]=-2*d.volume[i];}
    }
    for(auto& f:d.interior){
        double a=f.area/f.distance;
        auto poly=[&](int i){double z=x[i][1];return .25+z*(1.-z);};
        double v=a*(poly(f.i)-poly(f.j));
        auto flux=corrected_flux({.5,.5},{v,-v},0.,0.);
        for(int i:{f.i,f.j})if(!end(i)){
            J.emplace_back(i,i,a);J.emplace_back(i,i==f.i?f.j:f.i,-a);
            qres[i]+=(i==f.i?1.:-1.)*flux.total[0];
        }
    }
    Eigen::SparseMatrix<double> matrix(mesh.n,mesh.n);
    matrix.setFromTriplets(J.begin(),J.end());
    Eigen::SparseLU<Eigen::SparseMatrix<double>> lu;
    lu.compute(matrix);
    require(lu.info()==Eigen::Success,"Singular diffusion MMS operator");
    Vector z=lu.solve(b);
    require(lu.info()==Eigen::Success && z.allFinite(),"Invalid diffusion MMS correction");
    return {{"errors",{qres.lpNorm<1>()/(2*pi),(z-exact).lpNorm<Eigen::Infinity>()}}};
}
} // namespace ef::chem
