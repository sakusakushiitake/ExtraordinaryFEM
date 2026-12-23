#pragma once
#include <array>

namespace ef {
// One ordering for discharge transport, 1D sheath and 2D edge tracing.
constexpr int max_ions=8;
constexpr std::array<const char*,max_ions> ion_names={
    "Ar_plus","N2_plus","N_plus","N4_plus","N3_plus","ArN_plus","ArN2_plus","Ar2_plus"};
constexpr std::array<double,max_ions> ion_ar={1.,0.,0.,0.,0.,1.,1.,2.};
constexpr std::array<double,max_ions> ion_n2={0.,1.,.5,2.,1.5,.5,1.,0.};
constexpr std::array<double,max_ions> ion_mass_amu={
    39.948,28.0134,14.0067,56.0268,42.0201,53.9547,67.9614,79.896};
}
