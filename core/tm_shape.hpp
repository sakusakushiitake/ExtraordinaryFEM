#pragma once
#include "mesh.hpp"

namespace ef {
// Scalar TM interpolation in r H_phi. A local correction on edge i,j
// changes the linear trace to a linear function of r^2 when r varies.
// This represents both H_phi = a r (constant axial curl) and b/r (TEM)
// without extra unknowns. At r=0 the latter is excluded. Every edge
// trace uses only its two end values even on unstructured triangles.
struct RadialTM {
    double coeff[3][3]{},dr[3]{},dz[3]{};
    RadialTM(const Triangle& t,const Mesh& m){
        for(int i=0;i<3;++i){
            double a=m.x[t.v[i]][0];
            if(a==0.)continue;
            for(int j=0;j<3;++j){
                double b=m.x[t.v[j]][0];
                coeff[i][j]=2*a*b/(a+b);
                dr[i]+=coeff[i][j]*t.dr[j];
                dz[i]+=coeff[i][j]*t.dz[j];
            }
        }
    }
    double value(int i,const std::array<double,4>& x)const{
        return coeff[i][0]*x[0]+coeff[i][1]*x[1]+coeff[i][2]*x[2];
    }
    void basis(const Triangle& t,const std::array<double,4>& x,
               double* h,double* cr,double* cz)const{
        for(int j=0;j<3;++j){
            double v=value(j,x);
            h[j]=v*x[j];
            cr[j]=-v*t.dz[j]-dz[j]*x[j];
            cz[j]= v*t.dr[j]+dr[j]*x[j];
        }
    }
    void curl(const Triangle& t,const std::array<double,4>& x,
              const std::array<CVec,2>& sol,std::array<C,2>& r,std::array<C,2>& z)const{
        double h[3],cr[3],cz[3];
        basis(t,x,h,cr,cz);
        for(int i=0;i<2;++i){
            r[i]=cr[0]*sol[i][t.v[0]]+cr[1]*sol[i][t.v[1]]+cr[2]*sol[i][t.v[2]];
            z[i]=cz[0]*sol[i][t.v[0]]+cz[1]*sol[i][t.v[1]]+cz[2]*sol[i][t.v[2]];
        }
    }
    static double weight(double a,double b,double t){
        return a*(1.-t)+t*2*a*b/(a+b);
    }
};
} // namespace ef
