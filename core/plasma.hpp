#pragma once
#include "transport.hpp"

namespace ef {
namespace chem { struct Network; }

Output general_plasma(const Mesh&,const Values&,const Media&,const chem::Network&,
                      const Fields&,moment::Provider&,Progress);
bool verify_general_plasma_state_copy();
} // namespace ef
