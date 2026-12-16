#pragma once
#include <chrono>

namespace ef {
// Per-call stopwatch for consecutive, non-overlapping solver phases.
struct Stopwatch {
    using Clock=std::chrono::steady_clock;
    Clock::time_point start=Clock::now();
    double lap(){
        auto now=Clock::now();
        double seconds=std::chrono::duration<double>(now-start).count();
        start=now;
        return seconds;
    }
};
}
