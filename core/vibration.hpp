#pragma once
#include "transport.hpp"

namespace ef {
// Auxiliary thermodynamic table, with a separate (finer) vibrational axis
// from the electron kinetic table. All energies are relative to N2(X,v=0).
struct Vibrations {
    struct Point {
        int index;
        double t;
        double operator()(const Vec& a,int start=0)const{
            return std::lerp(a[index+start],a[index+start+1],t);
        }
    };
    static Point locate(const Vec& grid, double x){
        int j=std::clamp(int(std::upper_bound(grid.begin(),grid.end(),x)-grid.begin())-1,0,int(grid.size())-2);
        return {j,std::clamp((x-grid[j])/(grid[j+1]-grid[j]),0.,1.)};
    }
    struct Local {
        double T=0.,p0=1.,last=0.,cx=0.,cx_energy=0.,vt=0.;
        double T_high=0.,p14_24=0.,cx_hi=0.,q_vv=0.;
        double p1=0.,p46=0.,e46=0.,vv=0.,escape_rate=0.;
    };
    using Row=std::array<double,46>;
    struct Table {
        Vec axis,rows;
        int start,width;
        void load(const Fields& data,std::string name,int first,int size){
            start=first;width=size;
            auto key="rx_vib_"+name;
            axis=data.at(key+"_axis");rows=data.at(key);
            require(axis.size()>1 && std::is_sorted(axis.begin(),axis.end()) &&
                    rows.size()==width*axis.size(),"Invalid V4 manifold");
        }
        void lookup(Row& out,double mean,const Row* eq=nullptr,double anchor=0.)const{
            int j=std::lower_bound(axis.begin(),axis.end(),mean)-axis.begin();
            int l=std::max(0,j-1),r=std::min(j,int(axis.size())-1);
            double a=axis[l],b=axis[r];
            const double *left=&rows[l*width],*right=&rows[r*width];
            if(eq && a<anchor && anchor<b){
                if(mean<=anchor){b=anchor;right=eq->data()+start;}
                else {a=anchor;left=eq->data()+start;}
            }
            double w=b>a?(mean-a)/(b-a):0.;
            for(int i=0;i<width;++i)out[start+i]=(1-w)*left[i]+w*right[i];
        }
    };
    Table low,treanor,high,tail,full;
    // Maxwellian state-to-state energy coefficients per initial level,
    // summed separately for excitation and de-excitation. The EEDF sets
    // each gross power. Only the band partition uses this approximation.
    Table up_total,up_high,down_total,down_high;
    bool resolved_pump=false,products=false;
    bool v4_active=false;
    int law=0;
    double ct_tail=0.;
    Row E46{},E46_step{};
    static constexpr double K=kb/q,Ediss=9.75;
    static double morse(int i){return i*(2358.57-14.324*(i+1))/8065.54429;}
    struct Bath {
        Row eq{},aeq{},ceq{},anchor{},forward{},reverse{},vt_lo{},vt_hi{},escape{};
        double lo=0.,hi=0.,mu_lo=0.,mu_hi=0.,Te,atoms,vt_escape=0.;
    };
    static Bath thermal_v4(double Tg,double Te=2.2,double atoms=.01){
        Bath b{};
        b.Te=Te;b.atoms=atoms;
        double z=0.,a=0.,h=0.;
        for(int i=0;i<46;++i)z+=b.eq[i]=std::exp(-morse(i)/(K*Tg));
        for(int i=0;i<46;++i){
            double w=b.eq[i]/=z;
            b.aeq[i]=i*w;
            if(i)b.ceq[i]=i*b.eq[i-1];
            (i<8?a:h)+=w;
            (i<8?b.lo:b.hi)+=w*morse(i);
        }
        for(int i=0;i<46;++i)b.anchor[i]=b.eq[i]/(i<8?a:std::max(h,1.e-300));
        b.mu_lo=b.lo/a;b.mu_hi=b.hi/std::max(h,1.e-300);
        return b;
    }
    void reconstruct_v4(double lo,double hi,double Tg,Row& out,double Te=2.2,double atoms=.01)const{
        out=reconstruct_v4(lo,hi,thermal_v4(Tg,Te,atoms));
    }
    Row reconstruct_v4(double lo,double hi,const Bath& b)const{
        require(lo>=0 && hi>=0 && lo/E46[7]+hi/E46[45]<=1.+1.e-14,"Unrealizable vibrational energies");
        if(std::abs(lo-b.lo)<=2.e-14*b.lo && std::abs(hi-b.hi)<=2.e-14*b.hi)return b.eq;
        Row ref;
        full.lookup(ref,hi,&b.eq,b.hi);
        double a=0.,h=0.,energy=0.;
        for(int i=0;i<8;++i){a+=ref[i];energy+=ref[i]*E46[i];}
        for(int i=8;i<46;++i)h+=ref[i];
        double deficit=(energy-lo)/std::max(a,1.e-12),excess=std::max(0.,deficit);
        double drive=sq(hi-b.hi)/(sq(hi-b.hi)+.0001);
        double hot=std::clamp((b.Te-1.)/1.2,0.,1.);
        double mu=(hi?hi/h:E46[8])+drive*(3*deficit-.20*hot);
        mu=std::min(E46[45],std::max({mu,E46[8],hi/std::max(1-lo/E46[7],1.e-15)}));
        double f=hi/mu,taper=drive/(1+sq(sq(excess/.22)));
        double ground=drive*(.47*excess/(1+2*excess)+hot*.10*std::exp(-.9*(b.Te-2.2))/(1+sq(excess/.15)));
        double excited=std::max(lo/E46[7],(1-f)*(1-ground));
        double mean=lo/std::max(excited,1.e-30),mix=drive/(1+sq(b.atoms/.002));
        Row out,t;
        low.lookup(out,mean,&b.anchor,b.mu_lo);treanor.lookup(t,mean);
        high.lookup(out,mu,&b.anchor,b.mu_hi);tail.lookup(t,mu);
        for(int i=0;i<8;++i)out[i]=excited*((1-mix)*out[i]+mix*t[i]);
        out[0]+=std::max(1-f-excited,0.);
        for(int i=8;i<46;++i)out[i]=f*((1-taper)*out[i]+taper*t[i]);
        return out;
    }

    // Fixed bath per Newton solve. Project the five V-T jumps onto both
    // moments once, including the signed cross-cut contribution.
    Bath bath(double T,double ar,double n2,double N,double scale,double Te)const{
        Bath b=thermal_v4(T,Te,N/std::max(n2,1.));
        double t=std::cbrt(T),kt=K*T,gap=Ediss-E46[45];
        double base=scale*n2*(law==2?2.5e-20:8.e-21)*std::pow(T/300.,1.5);
        for(int d=1;d<=45;++d){
            double k=base/(1+(d==1));
            if(!law)k*=std::exp(-.28*(std::hypot(double(d),6.)-6.)*std::cbrt(300./T));
            b.forward[d]=k;
            b.reverse[d]=k*std::exp(-d*(2*14.324/8065.54429)/kt);
            int i=46-d;
            b.escape[i]=k*i*46*std::exp(std::min(E46[i]-E46[i-1]-gap,0.)/kt);
        }
        for(int i=1;i<=46;++i){
            double mol=molecule*(ar+n2)*3.e-10*std::exp(-400/t+886/sq(t))*i*std::exp(1.94*(i-1)/t);
            // Full atomic rate (V2 retains its 0.2 afterglow factor).
            double at=0.;
            if(i>=7)at=2.212e4/std::pow(T,1.426)*std::exp(-3.210e4/(std::pow(T,.8147)*i)+2.521e5/(std::pow(T,1.044)*i*i));
            if(i>=9)at+=9.240e4/std::pow(T,1.635)*std::exp(-1.823e4/(std::pow(T,.6984)*i)+9.893e3/(std::pow(T,.4376)*i*i));
            at*=atom*N*1.e-16;
            if(i==46){b.vt_escape=(mol+at)*std::exp(-gap/kt);break;}
            for(int j=i-1;j>=std::max(0,i-5);--j){
                double down=at+(j==i-1?mol:0.),up=down*std::exp((E46[j]-E46[i])/kt);
                auto& dst=i<8?b.vt_lo:b.vt_hi;
                auto& src=j<8?b.vt_lo:b.vt_hi;
                dst[i]+=down*E46[i];dst[j]-=up*E46[i];
                src[i]-=down*E46[j];src[j]+=up*E46[j];
            }
        }
        return b;
    }
    struct Sources {
        double S_lo_vv=0.,S_hi_vv=0.,Q_vv=0.,Q_vt_lo=0.,Q_vt_hi=0.;
        double diss_rate=0.,diss_energy=0.,diss_lo=0.;
    };
    Sources v4_sources(const Row& p,const Bath& b)const{
        Sources s;
        bool thermal=p==b.eq;
        Row a,c;
        s.diss_rate=b.vt_escape*p[45];
        for(int i=0;i<46;++i){
            s.Q_vt_lo+=(p[i]-b.eq[i])*b.vt_lo[i];
            s.Q_vt_hi+=(p[i]-b.eq[i])*b.vt_hi[i];
            a[i]=i*p[i];
            if(!i)continue;
            c[i]=i*p[i-1];
            double escape=b.escape[i]*p[i]*p[45];
            s.diss_rate+=escape;
            s.diss_energy+=escape*(E46[i]-E46[i-1]);
            if(i<=8)s.diss_lo+=escape*((i<8?E46[i]:0.)-E46[i-1]);
        }
        for(int d=1;d<=44;++d){
            if(thermal)continue;
            double fd=b.forward[d],rd=b.reverse[d],anh=d*(2.*14.324/8065.54429);
            double s_hi_d=0.,q_vv_d=0.;
            for(int i=1;i<=45-d;++i){
                double cur=fd*(a[i]*c[i+d]-b.aeq[i]*b.ceq[i+d])
                          -rd*(c[i]*a[i+d]-b.ceq[i]*b.aeq[i+d]);
                s_hi_d+=cur*(E46_step[i+d]-E46_step[i]);
                q_vv_d+=cur;
            }
            s.S_hi_vv+=s_hi_d;
            s.Q_vv+=q_vv_d*anh;
        }
        s.diss_energy+=s.diss_rate*E46[45];
        s.S_lo_vv=-s.Q_vv-s.S_hi_vv;
        return s;
    }
    Sources v4_sources(double lo,double hi,double Tg,double ar,double n2,double N,double scale,double Te=2.2)const{
        auto b=bath(Tg,ar,n2,N,scale,Te);
        return v4_sources(reconstruct_v4(lo,hi,b),b);
    }
    Local moments_fast(const Row& p,double constant)const{
        Local a;
        a.p0=p[0];
        for(int i=0;i<46;++i){
            double k=level?(i==0?1.2e-17:i==1?3.e-16:i<4?7.6e-16:ct_tail):constant;
            double energy=k*p[i]*E46[i];
            a.cx_energy+=energy;
            if(i>=8)a.cx_hi+=energy;
            if(i>=4 && i<=6)a.e46+=p[i]*E46[i];
        }
        return a;
    }
    Local moments(const Row& p,double constant)const{
        Local a;
        a.p0=p[0];a.p1=p[1];a.last=p[45];
        auto temp=[&](int i){
            return p[i] && p[i+1] && p[i]!=p[i+1]?
                (E46[i+1]-E46[i])/(K*(std::log(p[i])-std::log(p[i+1]))):0.;
        };
        a.T=temp(0);a.T_high=temp(8);
        for(int i=0;i<46;++i){
            double k=level?(i==0?1.2e-17:i==1?3.e-16:i<4?7.6e-16:ct_tail):constant;
            a.cx+=k*p[i];a.cx_energy+=k*p[i]*E46[i];
            if(i>=8)a.cx_hi+=k*p[i]*E46[i];
            if(i>=4 && i<=6){a.p46+=p[i];a.e46+=p[i]*E46[i];}
            if(i>=14 && i<=24)a.p14_24+=p[i];
        }
        return a;
    }
    void update_v4(int i,double lo,double hi,const Bath& b,double constant){
        auto p=reconstruct_v4(lo,hi,b);
        update_v4_cached(i,p,v4_sources(p,b),constant);
    }
    void update_v4_cached(int i,const Row& p,const Sources& s,double constant){
        auto& a=gas[i];
        a=moments(p,constant);
        a.vt=s.Q_vt_lo+s.Q_vt_hi;
        a.q_vv=s.Q_vv;
        a.escape_rate=s.diss_rate;
    }
    bool active=false,level=false;
    bool vv_active=false;
    Vec phi_vv;
    double atom=1.,molecule=1.,inlet=0.;
    std::array<double,3> quench{};
    Vec T,Tv,E,p0,last,k_m,k_a,k_c,k_ce;
    double e1=.289;
    Vec p1_tab,p46_tab,e46_tab;
    std::vector<Local> gas;
    explicit Vibrations(int n,const Fields& data,const Values& p) {
        active=get(p,"vibration")!=0.;
        if(!active)return;
        level=get(p,"vib_charge")!=0.;
        quench={get(p,"vibration_wafer"),get(p,"vibration_wall"),get(p,"vibration_window")};
        atom=get(p,"vt_atoms",1.);
        molecule=get(p,"vt_molecules",1.);
        T=data.at("rx_vib_T");Tv=data.at("rx_vib_Tv");E=data.at("rx_vib_E");p0=data.at("rx_vib_p0");
        last=data.at("rx_vib_pmax");k_m=data.at("rx_vib_km");k_a=data.at("rx_vib_ka");
        k_c=data.at("rx_vib_ct");k_ce=data.at("rx_vib_ctv");
        auto optional=[&](const char* key,Vec& table){
            if(!data.contains(key))return;
            table=data.at(key);
            require(table.size()==E.size(),"Invalid vibrational moments");
        };
        optional("rx_vib_p1",p1_tab);
        optional("rx_vib_p46",p46_tab);
        optional("rx_vib_e46",e46_tab);
        if(data.contains("rx_vib_E1"))e1=data.at("rx_vib_E1").at(0);
        for(auto& a:{&T,&Tv,&E})require(a->size()>1 && std::is_sorted(a->begin(),a->end()),"Invalid vibration grid");
        for(auto& a:{&p0,&last,&Tv,&k_c,&k_ce})require(a->size()==E.size(),"Invalid vibration table");
        if(data.contains("rx_vib_v4")){
            double change=get(p,"vib_ct_v4_rate",1.2e-17)-data.at("rx_vib_v4").at(0);
            if(change!=0.)for(size_t i=0;i<E.size();++i){
                k_c[i]+=change*data.at("rx_vib_tail").at(i);
                k_ce[i]+=change*data.at("rx_vib_tail_energy").at(i);
            }
        }
        require(k_m.size()==E.size()*T.size() && k_a.size()==k_m.size(),"Invalid V-T rates");
        vv_active=get(p,"vv_heating")!=0.;
        v4_active=get(p,"two_moment_vdf")!=0.;
        if(v4_active){
            vv_active=true;
            const auto& levels=data.at("rx_vib_E46");
            require(levels.size()==46,"Invalid Morse ladder");
            std::copy(levels.begin(),levels.end(),E46.begin());
            for(int i=0;i<46;++i)require(std::abs(E46[i]-morse(i))<1.e-13,"Invalid Morse energy");
            e1=E46[1];
            for(int i=8;i<46;++i)E46_step[i]=E46[i]-(i==8?0.:E46[i-1]);
            law=int(data.at("rx_vib_rate_model").at(0));
            ct_tail=get(p,"vib_ct_v4_rate",1.2e-17);
            low.load(data,"LOW",0,8);treanor.load(data,"TREANOR",0,8);
            high.load(data,"HIGH",8,38);tail.load(data,"TAIL",8,38);
            full.load(data,"FULL",0,46);
            resolved_pump=data.contains("rx_vib_up_total");
            products=get(p,"vibration_products")!=0.;
            if(resolved_pump){
                up_total.load(data,"up_total",0,46);
                up_high.load(data,"up_high",0,46);
                down_total.load(data,"down_total",0,46);
                down_high.load(data,"down_high",0,46);
            }
        }else if(vv_active){
            require(data.contains("rx_vib_phi_vv"),"Missing V-V heating table");
            phi_vv=data.at("rx_vib_phi_vv");
            require(phi_vv.size()==E.size()*T.size(),"Invalid V-V heating table");
        }
        inlet=locate(Tv,get(p,"gas_temperature"))(E);
        gas.resize(n);
    }
    void update(int i,double energy,double ar,double n2,double N,double Tg,double constant){
        auto t=locate(T,Tg),v=locate(E,energy);
        auto rate=[&](const Vec& k){
            return std::lerp(v(k,t.index*E.size()),v(k,(t.index+1)*E.size()),t.t);
        };
        auto& a=gas[i];
        a.T=v(Tv);a.p0=v(p0);a.last=v(last);
        a.vv=vv_active?(1./Tg-1./a.T)*rate(phi_vv):0.;
        if(!p1_tab.empty())a.p1=v(p1_tab);
        if(!p46_tab.empty())a.p46=v(p46_tab);
        if(!e46_tab.empty())a.e46=v(e46_tab);
        a.cx=level?v(k_c):constant;
        a.cx_energy=level?v(k_ce):constant*energy;
        a.vt=molecule*(ar+n2)*rate(k_m)+atom*N*rate(k_a);
    }
    double transfer(int i,double constant)const{return active?gas[i].cx:constant;}
};
} // namespace ef
