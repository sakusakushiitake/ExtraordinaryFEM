#pragma once
#include "sheath.hpp"

namespace ef {
// Harmonic balance with a sinusoidal source, independently evaluated bulk
// impedances, a series RLC network and two nonlinear sheath boundary ODEs.
// Use the fundamental current as phase reference.  The period map and its
// tangent are solved at the same implicit midpoints (including the start
// charge derivative); there are no time-domain turn-on cycles.
struct Harmonics {
    const Values& p;
    const Sheath& wa;
    const Sheath& gr;
    const CVec& bulk;
    int H,M,n,type;
    double target,w,dt,Cb,Rs,Ls,stochastic;
    CVec Z;
    std::vector<Vec> tr;
    Vec x,vhat,res,dv;
    Vec wa_slope,wa_f,gr_slope,gr_f;
    double vs=1;
    int evaluations=0;
    RFState& r;
    Harmonics(const Values& params,const Sheath& a,const Sheath& b,const CVec& impedance,RFState& state)
      :p(params),wa(a),gr(b),bulk(impedance),H((int)bulk.size()),M(2*H),n((int)state.current.size()),
       type((int)get(p,"bias_type")),target(get(p,type==1?"bias_power":"bias_voltage")),
       w(2*pi*get(p,"bias_frequency")),dt(2*pi/(w*n)),Cb(get(p,"blocking_capacitance")),
       Rs(get(p,"rf_series_resistance")),Ls(get(p,"rf_series_inductance")),stochastic(2*state.stochastic/sq(state.amp)),
       Z(H),tr(M,Vec(n)),x(M),vhat(M),res(M),dv(n),wa_slope(n),wa_f(n),gr_slope(n),gr_f(n),r(state){
        require(H>1 && 4*H<=n && H<=32 && target>0,"Invalid RF harmonic resolution");
        vs=std::max(1.e-5,r.peakV);
        x[0]=r.amp;
        for(int h=0;h<H;++h){
            double omega=(h+1)*w;
            Z[h]=bulk[h]+C(Rs+stochastic,omega*Ls-1./(omega*Cb));
            for(int i=0;i<n;++i){
                double phi=2*pi*(h+1)*i/n;
                tr[2*h][i]=std::cos(phi);tr[2*h+1][i]=std::sin(phi);
            }
        }
    }
    void add(Vec& y,const Vec& f,double a) const{
        for(int i=0;i<n;++i)y[i]+=a*f[i];
    }
    void update(){
        ++evaluations;++r.evaluations;
        std::fill(r.current.begin(),r.current.end(),0.);
        for(int j=0;j<M;++j)add(r.current,tr[j],x[j]);
        double rw=wa.cycle(1.,dt,r.current,r.Vw),rg=gr.cycle(-1.,dt,r.current,r.Vg);
        r.closure=std::max(std::abs(rw),std::abs(rg));
        r.wafer=std::accumulate(r.Vw.begin(),r.Vw.end(),0.)/n;
        r.ground=std::accumulate(r.Vg.begin(),r.Vg.end(),0.)/n;
        r.dc=r.ground-r.wafer+r.bulk_drop;
        r.charge_offset=-Cb*r.dc;
        for(int i=0;i<n;++i){
            r.Va[i]=r.Vg[i]-r.Vw[i]+r.wafer-r.ground;
            r.capacitor_voltage[i]=-r.dc;
        }
        r.bulk=r.external=r.stochastic=0;
        double current2=0.;
        for(int h=0;h<H;++h){
            double a=x[2*h],b=x[2*h+1],mag2=.5*(sq(a)+sq(b));
            current2+=mag2;
            r.bulk+=mag2*bulk[h].real();
            C v=Z[h]*C(a,-b);
            add(r.Va,tr[2*h],v.real());
            add(r.Va,tr[2*h+1],-v.imag());
            add(r.capacitor_voltage,tr[2*h],-b/((h+1)*w*Cb));
            add(r.capacitor_voltage,tr[2*h+1],a/((h+1)*w*Cb));
        }
        r.external=Rs*current2;r.stochastic=stochastic*current2;
        r.delivered=dot(r.Va,r.current)/n;
        for(int j=0;j<M;++j)vhat[j]=2*dot(r.Va,tr[j])/n;
        r.peakV=std::hypot(vhat[0],vhat[1]);
        // The source is sinusoidal. Constrain its fundamental power.
        // The final audit uses the full waveform and all harmonics.
        res[0]=(type==1?.5*x[0]*vhat[0]:r.peakV)/target-1.;
        res[1]=x[1];
        for(int j=2;j<M;++j)res[j]=vhat[j]/vs;
    }
    void slopes(const Sheath& s,const Vec& v,Vec& inv,Vec& f)const{
        for(int i=0;i<n;++i){
            double c=s.capacitance(v[i],s.charge(v[i]));
            inv[i]=1./(c+.5*dt*s.electrons(std::max(0.,v[i]))/s.Te);
            f[i]=2*c*inv[i]-1;
        }
    }
    // For the voltage contribution -Vw or +Vg the two sign changes
    // cancel, so both tangent maps use the same current orientation.
    void tangent(const Vec& inv,const Vec& f,const Vec& direction){
        double a=1,b=0;
        for(int i=0;i<n;++i){
            a*=f[i];
            b=f[i]*b+.5*dt*(1+f[i])*direction[i];
        }
        double Q=b/std::max(1.e-16,1.-a);
        for(int i=0;i<n;++i){
            double d=.5*dt*direction[i];
            dv[i]+=(Q+d)*inv[i];
            Q=f[i]*Q+(1.+f[i])*d;
        }
    }
    Vec correction(){
        slopes(wa,r.Vw,wa_slope,wa_f);slopes(gr,r.Vg,gr_slope,gr_f);
        Vec A(M*M),dx(M);
        for(int j=0;j<M;++j){
            if(j==1){A[M+1]=1.;continue;}
            int h=j/2;C coeff=Z[h]*(j%2?-I:C(1.));
            for(int i=0;i<n;++i)dv[i]=coeff.real()*tr[2*h][i]-coeff.imag()*tr[2*h+1][i];
            tangent(wa_slope,wa_f,tr[j]);tangent(gr_slope,gr_f,tr[j]);
            A[j]=type==1?((j==0?.5*vhat[0]:0.)+x[0]*dot(dv,tr[0])/n)/target:
                2*(dot(dv,tr[0])*vhat[0]+dot(dv,tr[1])*vhat[1])/(n*r.peakV*target);
            for(int k=2;k<M;++k)A[k*M+j]=2*dot(dv,tr[k])/(n*vs);
        }
        for(int j=0;j<M;++j)dx[j]=-res[j];
        // Row pivoting. Only 2*H unknowns even with thousands of phases.
        for(int j=0;j<M;++j){
            int p=j;
            for(int k=j+1;k<M;++k)if(std::abs(A[k*M+j])>std::abs(A[p*M+j]))p=k;
            require(std::abs(A[p*M+j])>1.e-18,"Singular RF harmonic Jacobian");
            if(p!=j){
                std::swap(dx[j],dx[p]);
                for(int l=j;l<M;++l)std::swap(A[j*M+l],A[p*M+l]);
            }
            for(int k=j+1;k<M;++k){
                double a=A[k*M+j]/A[j*M+j];
                dx[k]-=a*dx[j];
                for(int l=j+1;l<M;++l)A[k*M+l]-=a*A[j*M+l];
            }
        }
        for(int j=M-1;j>=0;--j){
            for(int k=j+1;k<M;++k)dx[j]-=A[j*M+k]*dx[k];
            dx[j]/=A[j*M+j];
        }
        return dx;
    }
    void solve(const Vec& previous,bool continuation=false){
        if(continuation){
            x=previous;
            update();
        }else{
            update();
            if(previous.size()==x.size() && previous[0]>0){
                Vec best=x;
                double err=dot(res,res);
                for(double a:{1.,x[0]/previous[0]}){
                    for(int j=0;j<M;++j)x[j]=a*previous[j];
                    try{update();}catch(const std::runtime_error&){continue;}
                    if(dot(res,res)<err){best=x;err=dot(res,res);}
                }
                x=best;update();
            }
        }
        for(int iter=0;iter<36;++iter){
            double error=dot(res,res);
            if(error<1.e-16 && r.closure<1.e-7)break;
            auto dx=correction();
            Vec old=x;
            double a=dx[0]<-.8*x[0]?-.8*x[0]/dx[0]:1.;
            for(int back=0;back<18;++back){
                for(int j=0;j<M;++j)x[j]=old[j]+a*dx[j];
                try{
                    update();
                    if(dot(res,res)<(1.-.0001*a)*error)break;
                }catch(const std::runtime_error&){
                    // A trial step can exceed the representable sheath
                    // voltage near resonance. Retry only a shorter step.
                }
                if(back==17)throw std::runtime_error("No descent in RF harmonic balance");
                a*=.5;
            }
        }
        r.harmonic_error=std::sqrt(dot(res,res));
        require(r.harmonic_error<1.e-5 && r.closure<1.e-5,"RF harmonics failed to converge. Increase RF phase resolution or reduce harmonic order");
        r.spectrum=x;r.amp=x[0];r.thickness=r.wall_e=r.ground_e=0.;
        for(int i=0;i<n;++i){
            r.thickness_t[i]=wa.effective_width(r.Vw[i]);
            r.thickness+=r.thickness_t[i]/n;
            r.electron_current[i]=wa.electrons(r.Vw[i]);
            r.displacement[i]=r.current[i]+wa.Ii-r.electron_current[i];
            r.wafer_q[i]=wa.charge(r.Vw[i]);
            r.wafer_voltage[i]=r.Va[i]-r.capacitor_voltage[i];
            r.wall_e+=r.electron_current[i]*r.Vw[i]/(wa.Ii*n);
            r.ground_e+=gr.electrons(r.Vg[i])*r.Vg[i]/(gr.Ii*n);
        }
        double directed=wa.Ii*(r.wafer-r.wall_e)+gr.Ii*(r.ground-r.ground_e);
        r.balance=std::abs(r.delivered-r.external-r.bulk-r.stochastic-directed)/std::max(1.,r.delivered);
        double sec=get(p,"secondary_emission");
        r.heat=r.bulk+r.stochastic+std::max(0.,directed)*sec/(1+sec);
    }
};

inline RFState rf_circuit(const Values &p,const Sheath& wa,const Sheath& gr,const CVec& Z,
                           const RFState& previous,double bulk_drop){
    require(!Z.empty(),"Missing RF bulk impedance");
    double w=2*pi*get(p,"bias_frequency");
    double Rs=get(p,"rf_series_resistance"),Ls=get(p,"rf_series_inductance");
    auto r=circuit(p,wa,gr,Z[0].imag()/w+Ls,Z[0].real()+Rs,(int)get(p,"rf_samples",128),previous.amp,bulk_drop);
    r.spectrum={r.amp,0.};
    if(r.amp>0 && get(p,"discharge")!=4){
        if(Z.size()>1){
            RFState base=r;
            try{Harmonics(p,wa,gr,Z,r).solve(previous.spectrum);}
            catch(const std::runtime_error&){
                // Continue through a resistive auxiliary load at the upper
                // harmonics only. Every returned solution solves the undamped
                // circuit. Restore the fundamental state before each solve.
                if(Z.size()<3)throw;
                double ohms=base.peakV/base.amp;
                Vec seed;
                for(double factor:{.16,.035,.007,.001,0.}){
                    CVec damped=Z;
                    for(size_t h=1;h<damped.size();++h)damped[h]+=ohms*factor;
                    auto evals=r.evaluations;r=base;r.evaluations=evals;
                    Harmonics(p,wa,gr,damped,r).solve(seed,!seed.empty());
                    seed=r.spectrum;
                }
            }
        }
        else {
            r.external=.5*Rs*sq(r.amp);
            r.bulk-=r.external;r.heat-=r.external;
            for(size_t i=0;i<r.Va.size();++i){
                double phase=r.phase[i]*pi/180.;
                r.wafer_voltage[i]-=r.amp*(Rs*std::cos(phase)-w*Ls*std::sin(phase));
            }
        }
        if(Z.size()>1 && (Rs>0 || Ls>0)){
            for(size_t i=0;i<r.Va.size();++i){
                double phi=r.phase[i]*pi/180.;
                r.wafer_voltage[i]-=Rs*r.current[i];
                for(size_t h=0;h<Z.size();++h)
                    r.wafer_voltage[i]+=Ls*w*(h+1)*(r.spectrum[2*h]*std::sin((h+1)*phi)-r.spectrum[2*h+1]*std::cos((h+1)*phi));
            }
        }
    }
    return r;
}
} // namespace ef
