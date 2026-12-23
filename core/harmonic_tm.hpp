#pragma once
#include "fields.hpp"

namespace ef {
// One frozen hydrodynamic plasma and a separately factored Maxwell block
// at each positive harmonic. The static electrostatic problem is separate.
class HarmonicTM {
    const Mesh& mesh;
    const Media media;
    Pattern pattern;
    struct Block {
        Wave wave;
        CVec eps,sigma;
        std::array<CVec,2> ports;
        Block(const Mesh& m,const Pattern& pattern):wave(m,pattern,true,true){}
    };
    std::vector<std::unique_ptr<Block>> blocks;
    std::array<C,2> drive{};
    double wall;
    Int gas;
public:
    Vec density,collision;
    HarmonicTM(const Mesh&,Values,Media,const Fields&,int);
    size_t samples()const{return quadrature.size()*gas.size();}
    Output solve(int order,double incident,const C* force,size_t size,bool recover=false)const;
};
} // namespace ef
