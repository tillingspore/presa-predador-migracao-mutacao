#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>
#include <memory>
#include <string>

#ifdef __CUDACC__
#define PP_HD __host__ __device__
#else
#define PP_HD
#endif

namespace pp {
struct Counts { int prey = 0, predators = 0; };
struct Parameters { int cells; float prey_death, predator_death, predator_birth; };

// PCG32: each replicate has its own reproducible stream on CPU and GPU.
struct Random {
    std::uint64_t state = 0, increment = 1;
    PP_HD std::uint32_t next() {
        const auto old = state;
        state = old * 6364136223846793005ULL + increment;
        const auto x = static_cast<std::uint32_t>(((old >> 18U) ^ old) >> 27U);
        const auto r = static_cast<std::uint32_t>(old >> 59U);
        return (x >> r) | (x << ((-r) & 31));
    }
    PP_HD void seed(std::uint64_t seed_value, std::uint64_t replicate) {
        state = 0;
        increment = (replicate << 1U) | 1U;
        next(); state += seed_value; next();
    }
    PP_HD std::uint32_t bounded(std::uint32_t bound) {
        // Exact same draw/result as modulo; common grid sizes and neighbor counts are powers of two.
        if (bound && (bound & (bound - 1U)) == 0) return next() & (bound - 1U);
        const std::uint32_t threshold = -bound % bound;
        for (;;) { const auto r = next(); if (r >= threshold) return r % bound; }
    }
    PP_HD bool chance(float probability) {
        return static_cast<float>(next() >> 8U) * 0x1p-24f < probability;
    }
};

struct State { Random random; Counts counts; };
struct Grid {
    std::uint8_t* data;
    std::size_t stride;
    PP_HD std::uint8_t& operator[](int cell) const { return data[std::size_t(cell) * stride]; }
};

PP_HD inline void set(Grid grid, Counts& counts, int cell, std::uint8_t value) {
    counts.prey += int(value == 1) - int(grid[cell] == 1);
    counts.predators += int(value == 2) - int(grid[cell] == 2);
    grid[cell] = value;
}

PP_HD inline void initialize(Grid grid, State& state, int cells,
                             std::uint64_t seed, std::uint64_t replicate) {
    state.counts = Counts{};
    state.random.seed(seed, replicate);
    for (int cell = 0; cell < cells; ++cell) {
        grid[cell] = static_cast<std::uint8_t>(state.random.bounded(3));
        state.counts.prey += grid[cell] == 1;
        state.counts.predators += grid[cell] == 2;
    }
}

// Asynchronous random-site dynamics: events within a replicate stay ordered.
PP_HD inline void sweep(Grid grid, State& state, Parameters p,
                        const int* neighbors, const float* birth, std::size_t birth_stride = 1,
                        const int* offsets = nullptr) {
    if (state.counts.prey == 0 && state.counts.predators == 0) return;
    for (int event = 0; event < p.cells; ++event) {
        const int cell = static_cast<int>(state.random.bounded(p.cells));
        const auto occupant = grid[cell];
        if (occupant == 0) continue;
        const auto start = offsets ? std::size_t(offsets[cell]) : std::size_t(cell) * 4;
        const int degree = offsets ? offsets[cell + 1] - offsets[cell] : 4;
        if (state.random.chance(occupant == 1 ? p.prey_death : p.predator_death)) {
            set(grid, state.counts, cell, 0);
        } else if (occupant == 1) {
            int empty[4], count = 0;
            for (int direction = 0; direction < degree; ++direction) {
                const int target = neighbors[start + direction];
                if (grid[target] == 0) {
                    if (degree <= 4) empty[count] = target;
                    ++count;
                }
            }
            if (count) {
                int choice = static_cast<int>(state.random.bounded(count));
                int target = degree <= 4 ? empty[choice] : -1;
                if (degree > 4) for (int direction = 0; direction < degree; ++direction) {
                    const int candidate = neighbors[start + direction];
                    if (grid[candidate] == 0 && choice-- == 0) { target = candidate; break; }
                }
                if (state.random.chance(birth[std::size_t(target) * birth_stride])) set(grid, state.counts, target, 1);
            }
        } else if (degree) {
            const int target = neighbors[start + state.random.bounded(degree)];
            if (grid[target] == 1)
                set(grid, state.counts, target, state.random.chance(p.predator_birth) ? 2 : 0);
        }
    }
}

inline std::vector<int> make_neighbors(int side) {
    std::vector<int> result(std::size_t(side) * side * 4);
    for (int y = 0; y < side; ++y) for (int x = 0; x < side; ++x) {
        auto* n = &result[(std::size_t(y) * side + x) * 4];
        n[0] = (y + 1 == side ? 0 : y + 1) * side + x;
        n[1] = y * side + (x + 1 == side ? 0 : x + 1);
        n[2] = (y == 0 ? side - 1 : y - 1) * side + x;
        n[3] = y * side + (x == 0 ? side - 1 : x - 1);
    }
    return result;
}

struct RunOptions {
    char experiment_id[37]{}; // UUID; trivially copyable for CUDA kernel options.
    std::uint64_t replica_offset = 0;
    int steps = 10000, sample_every = 1;
    std::uint64_t seed = 1;
    double gpu_duty_cycle = 0.5;
    int resources = 1;
    float mutation_rate = 0;
    float prey_move = 0, predator_move = 0;
    double mutation_sigma = 0.1, trait_total = 0;
    bool track_individuals = false;
    bool sqlite_output = false; // Native legacy default; manager selects SQLite explicitly.
    bool database_enabled() const { return sqlite_output || track_individuals; }
    bool evolution_enabled() const { return resources > 1 || track_individuals || prey_move > 0 || predator_move > 0; }
    bool record_events() const { return track_individuals || (sqlite_output && output && evolution_enabled()); }
    bool radial = false;
    double neighbor_radius = 1;
    double rewire_probability = 0;
    std::uint64_t network_seed = 1, network_swaps = 0;
    std::uint64_t network_hash = 0;
    bool output = true;
    bool independent_terrains = false;
    std::size_t samples() const {
        return std::size_t(steps / sample_every) + 1 + (steps % sample_every != 0);
    }
};

#ifdef PP_CUDA
bool cuda_available();
// Persistent workspace; neighbors and shared terrain are uploaded only once.
class CudaBatch {
public:
    CudaBatch(Parameters p, const std::vector<int>& neighbors, RunOptions options, int capacity,
              const std::vector<int>& offsets = {});
    ~CudaBatch();
    CudaBatch(const CudaBatch&) = delete;
    CudaBatch& operator=(const CudaBatch&) = delete;
    int capacity() const;
    // Host input is [replica][cell] for independent terrains, otherwise [cell].
    std::vector<Counts> run(const std::vector<float>& birth, int first, int count,
                           const std::vector<float>& resources = {},
                           const std::vector<std::string>& genealogy_files = {});
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
#endif
} // namespace pp
