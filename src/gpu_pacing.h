#pragma once
#include <chrono>
#include <cmath>
#include <stdexcept>

namespace pp {
inline bool valid_gpu_duty_cycle(double fraction) {
    return std::isfinite(fraction) && fraction >= 0.01 && fraction <= 1.0;
}
// Conservative wall-time pacing: one work interval followed by proportional rest.
// This controls this process's average activity, not instantaneous utilization/power.
inline std::chrono::steady_clock::duration gpu_rest_time(
        std::chrono::steady_clock::duration work, double fraction) {
    if (!valid_gpu_duty_cycle(fraction)) throw std::invalid_argument("GPU duty cycle deve estar em [0.01,1]");
    if (work <= std::chrono::steady_clock::duration::zero()) return {};
    const auto rest = std::chrono::duration<double>(work) * ((1.0 - fraction) / fraction);
    return std::chrono::ceil<std::chrono::steady_clock::duration>(rest);
}
} // namespace pp
