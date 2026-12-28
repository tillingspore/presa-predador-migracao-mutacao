#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <fftw3.h>

namespace mbf {
struct Landscape {
    // Same file ordering as the legacy generator: x outermost, y innermost.
    std::vector<double> values;
    double critical_height;
};

// Owns one FFT workspace/plan; reuse it across seeds. Not shared between threads.
class Generator {
public:
    Generator(int side, double hurst, bool periodic = false);
    ~Generator();
    Generator(const Generator&) = delete;
    Generator& operator=(const Generator&) = delete;
    Landscape generate(std::uint64_t seed, double alpha, bool compute_threshold = true);
    int padded_side() const { return padded_; }
    int fft_side() const { return fft_side_; }
private:
    int side_, padded_, fft_side_;
    std::size_t cells_;
    std::vector<double> amplitudes_;
    fftw_complex* spectrum_ = nullptr;
    fftw_plan plan_ = nullptr;
};

void normalize(std::vector<double>& values);
} // namespace mbf
