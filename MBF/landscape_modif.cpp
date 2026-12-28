#include "landscape.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace mbf {
namespace {
int padded_side(int side) {
    if (side < 1) throw std::invalid_argument("L deve ser positivo");
    int padded = 1;
    while (padded < side) {
        if (padded > std::numeric_limits<int>::max() / 2)
            throw std::invalid_argument("L excede o limite da FFT");
        padded *= 2;
    }
    return padded;
}
double quantile(std::vector<double>& values, double fraction) {
    const double position = fraction * static_cast<double>(values.size() - 1);
    const auto lower = static_cast<std::size_t>(position);
    std::nth_element(values.begin(), values.begin() + lower, values.end());
    const double a = values[lower];
    if (lower + 1 == values.size()) return a;
    const double b = *std::min_element(values.begin() + lower + 1, values.end());
    return a + (position - static_cast<double>(lower)) * (b - a);
}
} // namespace

Generator::Generator(int side, double hurst, bool periodic)
    : side_(side), padded_(mbf::padded_side(side)) {
    if (!std::isfinite(hurst) || hurst < 0 || hurst > 1)
        throw std::invalid_argument("Hurst deve estar em [0,1]");
    if (!periodic && padded_ > std::numeric_limits<int>::max() / 4)
        throw std::invalid_argument("L excede o limite da FFT");
    fft_side_ = periodic ? padded_ : padded_ * 4;
    if (std::size_t(fft_side_) > std::numeric_limits<std::size_t>::max() /
                                  sizeof(fftw_complex) / std::size_t(fft_side_))
        throw std::length_error("FFT excede o espaço de endereços");
    cells_ = std::size_t(fft_side_) * fft_side_;
    const int half = fft_side_ / 2;
    amplitudes_.resize(std::size_t(half) * half);
    const double exponent = -(hurst + 1.0) / 2.0;
    for (int i = 0; i < half; ++i) for (int j = 0; j < half; ++j)
        amplitudes_[std::size_t(i) * half + j] = (i || j)
            ? std::pow(double(i) * i + double(j) * j, exponent) : 0.0;
    spectrum_ = fftw_alloc_complex(cells_);
    if (!spectrum_) throw std::bad_alloc();
    plan_ = fftw_plan_dft_2d(fft_side_, fft_side_, spectrum_, spectrum_, FFTW_FORWARD, FFTW_ESTIMATE);
    if (!plan_) {
        fftw_free(spectrum_);
        spectrum_ = nullptr;
        throw std::runtime_error("Não foi possível criar o plano FFTW");
    }
}
Generator::~Generator() {
    if (plan_) fftw_destroy_plan(plan_);
    if (spectrum_) fftw_free(spectrum_);
}
Landscape Generator::generate(std::uint64_t seed, double alpha, bool compute_threshold) {
    if (!std::isfinite(alpha) || alpha < 0 || alpha > 1)
        throw std::invalid_argument("alpha deve estar em [0,1]");
    std::mt19937_64 random(seed);
    std::normal_distribution<double> gaussian(0, 1);
    // Initialize ALL modes, including the Nyquist row/column skipped below.
    for (std::size_t i = 0; i < cells_; ++i) spectrum_[i][0] = spectrum_[i][1] = 0;
    constexpr double tau = 6.283185307179586476925286766559;
    const int n = fft_side_, half = n / 2;
    auto pair = [&](std::size_t a, std::size_t b, double amplitude) {
        const double radius = gaussian(random) * amplitude;
        const double phase = tau * std::generate_canonical<double, 53>(random);
        spectrum_[a][0] = spectrum_[b][0] = radius * std::cos(phase);
        spectrum_[a][1] = radius * std::sin(phase);
        spectrum_[b][1] = -spectrum_[a][1];
    };
    for (int i = 0; i < half; ++i) for (int j = 0; j < half; ++j) {
        if (i == 0 && j == 0) continue;
        const double amplitude = amplitudes_[std::size_t(i) * half + j];
        const auto ni = (n - i) % n, nj = (n - j) % n;
        pair(i + std::size_t(n) * nj, ni + std::size_t(n) * j, amplitude);
        pair(i + std::size_t(n) * j, ni + std::size_t(n) * nj, amplitude);
    }
    fftw_execute(plan_);
    Landscape result;
    result.values.resize(std::size_t(side_) * side_);
    for (int x = 0; x < side_; ++x) for (int y = 0; y < side_; ++y)
        result.values[std::size_t(x) * side_ + y] = spectrum_[x + std::size_t(y) * n][0];
    // The population simulator never uses Hcrit: skip its extra copy/selection there.
    result.critical_height = 0;
    if (compute_threshold) {
        std::vector<double> crop(std::size_t(padded_) * padded_);
        for (int x = 0; x < padded_; ++x) for (int y = 0; y < padded_; ++y)
            crop[std::size_t(x) * padded_ + y] = spectrum_[x + std::size_t(y) * n][0];
        result.critical_height = quantile(crop, 1 - alpha);
    }
    return result;
}
void normalize(std::vector<double>& values) {
    if (values.empty()) throw std::invalid_argument("Relevo vazio");
    for (double value : values)
        if (!std::isfinite(value)) throw std::invalid_argument("Relevo não finito");
    const auto bounds = std::minmax_element(values.begin(), values.end());
    const double low = *bounds.first, high = *bounds.second;
    if (!std::isfinite(low) || !std::isfinite(high)) throw std::invalid_argument("Relevo não finito");
    if (low == high) { std::fill(values.begin(), values.end(), 0.0); return; }
    const double scale = std::max(std::abs(low), std::abs(high));
    for (double& value : values)
        value = (value / scale - low / scale) / (high / scale - low / scale);
}
} // namespace mbf
