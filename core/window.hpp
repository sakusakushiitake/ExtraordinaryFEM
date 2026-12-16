#pragma once
#include "fields.hpp"

namespace ef {
std::array<double,3> tm_edge_mass(const Mesh&,const Boundary&,bool);
class WindowMap {
    struct Impl;
    std::shared_ptr<const Impl> impl;
public:
    Values stats;
    WindowMap(const Mesh&,double level,const Values&,const Media&,const std::vector<Fields>&,double cut);
    std::vector<Values> screen(const Mesh&)const;
    std::vector<Values> screen_shape(const Values&,const Vec&,double)const;
};
}
