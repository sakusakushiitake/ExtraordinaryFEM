#pragma once
#include "fields.hpp"
#include <memory>

namespace ef {
// Vertices persist, and new vertices are exact edge midpoints. An
// interpolation and its transpose therefore need just two indices per
// added vertex regardless of the number of levels. The hierarchy is
// serialized by marking original cell indices at each refinement.
struct WaveGrid {
    const Mesh& base;
    std::unique_ptr<Mesh> finer;
    std::vector<std::array<int,2>> parents;
    Int owner;
    Vec marks;
    int level=0;
    bool limited=false;
    explicit WaveGrid(const Mesh& m) : base(m) {}
    const Mesh& mesh()const{return finer? *finer:base;}
    bool refine(Int selected,int limit);
    void replay(const Vec& data,int limit=500000);
    Vec interpolate(const Vec& u)const;
    void project(Output& o)const;
    void restrict_density(Vec& y)const;
    void restrict_tracks(Fields& nodes,Fields& cells)const;
};

struct NestedTM {
    WaveGrid grid;
    const Values& settings;
    const Media& mat;
    std::unique_ptr<Pattern> pattern;
    std::unique_ptr<Wave> wave;
    bool plasma;
    Fields history;
    int levels;
    NestedTM(const Mesh&,const Values&,const Media&,bool drude,const Fields& start={});
    void build();
    Output solve(const Vec& ne,const Vec& nu,const Vec& temp,bool full,bool advance=false,const Vec* physical_temp=nullptr);
    void save(Fields& state)const;
    bool complete()const{return grid.level>=levels || grid.limited;}
};
} // namespace ef
