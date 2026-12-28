#include "simulation.h"
#include "gpu_pacing.h"
#include "neighborhood.h"
#include <set>
#include <cassert>
#include <iostream>

int main() {
    for (int side : {1, 2, 3, 4, 8}) for (double radius : {0.0, 0.99, 1.0, std::sqrt(2.0), 2.0, 8.0}) {
        const auto topology = pp::radial_neighbors(side, radius);
        const int cells = side * side;
        assert(topology.offsets.size() == std::size_t(cells + 1));
        for (int cell = 0; cell < cells; ++cell) {
            std::set<int> expected, actual;
            for (int other = 0; other < cells; ++other)
                if (other != cell && pp::radial_distance(cell, other, side) <= radius) expected.insert(other);
            for (int i = topology.offsets[cell]; i < topology.offsets[cell+1]; ++i)
                assert(actual.insert(topology.neighbors[i]).second);
            assert(actual == expected);
        }
        if (side >= 3 && radius == 1) assert(topology.neighbors == pp::make_neighbors(side));
    }
    for (double radius : {0.0, 1.0, 2.0, 20.0}) for (double probability : {0.0, 0.1, 1.0}) {
        auto network = pp::radial_neighbors(8, radius);
        auto repeat = network;
        auto original = network;
        const auto count = pp::rewire_neighbors(network, probability, 123);
        assert(count == pp::rewire_neighbors(repeat, probability, 123));
        assert(network.neighbors == repeat.neighbors);
        assert(network.offsets == original.offsets);
        if (probability == 0 || radius == 0 || radius == 20) assert(network.neighbors == original.neighbors);
        if (probability == 1 && radius == 2) assert(count > 0 && network.neighbors != original.neighbors);
        for (int cell=0; cell<64; ++cell) {
            std::set<int> unique;
            for (int i=network.offsets[cell]; i<network.offsets[cell+1]; ++i) {
                const int other=network.neighbors[i];
                assert(other != cell && unique.insert(other).second);
                bool reverse=false;
                for (int j=network.offsets[other]; j<network.offsets[other+1]; ++j)
                    reverse |= network.neighbors[j]==cell;
                assert(reverse);
            }
        }
    }
    assert(pp::radial_neighbors(8, 1).offsets[1] == 4);
    assert(pp::radial_neighbors(8, std::sqrt(2.0)).offsets[1] == 8);
    assert(pp::radial_neighbors(8, 2).offsets[1] == 12);
    for (double radius : {-1.0, std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()}) {
        bool rejected = false;
        try { pp::radial_neighbors(8, radius); } catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    using namespace std::chrono;
    for (double fraction : {0.01, 0.25, 0.5, 1.0}) {
        const auto work = milliseconds(123);
        const auto rest = pp::gpu_rest_time(work, fraction);
        const double achieved = duration<double>(work).count() / duration<double>(work + rest).count();
        assert(achieved <= fraction + 1e-12);
    }
    assert(pp::gpu_rest_time(milliseconds(100), 0.5) == milliseconds(100));
    assert(pp::gpu_rest_time(milliseconds(100), 1.0) == steady_clock::duration::zero());
    for (double fraction : {0.0, -0.5, 1.1}) {
        bool rejected = false;
        try { (void)pp::gpu_rest_time(milliseconds(1), fraction); }
        catch (const std::invalid_argument&) { rejected = true; }
        assert(rejected);
    }
    // PCG reference vector: initstate=42, initseq=54.
    pp::Random random;
    random.seed(42, 54);
    assert(random.next() == 0xa15c02b7U);
    for (int i = 0; i < 10000; ++i) {
        assert(!random.chance(0));
        assert(random.chance(1));
        assert(random.bounded(7) < 7);
    }
    for (std::uint32_t bound : {1U, 2U, 3U, 4U, 7U, 65536U, 2147483649U}) {
        pp::Random optimized, reference;
        optimized.seed(123, 456);
        reference = optimized;
        for (int i = 0; i < 1000; ++i) {
            const auto threshold = -bound % bound;
            std::uint32_t draw;
            do { draw = reference.next(); } while (draw < threshold);
            assert(optimized.bounded(bound) == draw % bound);
            assert(optimized.state == reference.state);
        }
    }
    for (int side : {1, 2, 3, 16}) {
        const int cells = side * side;
        const auto neighbors = pp::make_neighbors(side);
        for (int cell = 0; cell < cells; ++cell) {
            const int x = cell % side, y = cell / side;
            assert(neighbors[cell * 4] == ((y + 1) % side) * side + x);
            assert(neighbors[cell * 4 + 1] == y * side + (x + 1) % side);
            assert(neighbors[cell * 4 + 2] == ((y + side - 1) % side) * side + x);
            assert(neighbors[cell * 4 + 3] == y * side + (x + side - 1) % side);
        }
        std::vector<std::uint8_t> data(cells), strided(cells * 3, 99);
        std::vector<float> birth(cells), strided_birth(cells * 3, -1.0f);
        for (int cell = 0; cell < cells; ++cell) {
            birth[cell] = float((cell * 13) % 11) / 10.0f;
            strided_birth[cell * 3 + 1] = birth[cell];
        }
        pp::State state, other;
        pp::Grid grid{data.data(), 1}, second{strided.data() + 1, 3};
        pp::initialize(grid, state, cells, 42, 17);
        pp::initialize(second, other, cells, 42, 17);
        for (int t = 0; t < 200; ++t) {
            pp::Counts actual;
            for (int cell = 0; cell < cells; ++cell) {
                assert(grid[cell] <= 2);
                assert(grid[cell] == second[cell]);
                assert(strided[cell * 3] == 99 && strided[cell * 3 + 2] == 99);
                actual.prey += grid[cell] == 1;
                actual.predators += grid[cell] == 2;
            }
            assert(actual.prey == state.counts.prey);
            assert(actual.predators == state.counts.predators);
            assert(actual.prey == other.counts.prey);
            assert(actual.predators == other.counts.predators);
            const pp::Parameters p{cells, 0.1f, 0.05f, 0.4f};
            pp::sweep(grid, state, p, neighbors.data(), birth.data());
            pp::sweep(second, other, p, neighbors.data(), strided_birth.data() + 1, 3);
        }
        // No births and certain deaths must eventually empty the grid.
        for (int t = 0; t < 100; ++t)
            pp::sweep(grid, state, {cells, 1, 1, 0}, neighbors.data(), birth.data());
        assert(state.counts.prey == 0 && state.counts.predators == 0);
    }
    std::cout << "engine: OK\n";
}
