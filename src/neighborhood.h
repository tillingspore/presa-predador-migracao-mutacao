#pragma once
#include "simulation.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace pp {
// Unit lattice spacing, minimum-image Euclidean distance on the periodic square.
inline double radial_distance(int a, int b, int side) {
    if (side < 1 || a < 0 || b < 0 || a >= std::int64_t(side)*side || b >= std::int64_t(side)*side)
        throw std::invalid_argument("Sítio/distância inválido");
    int dx = std::abs(a % side - b % side), dy = std::abs(a / side - b / side);
    dx = std::min(dx, side - dx); dy = std::min(dy, side - dy);
    return std::hypot(double(dx), double(dy));
}
struct Neighborhood {
    std::vector<int> neighbors, offsets;
};
inline Neighborhood radial_neighbors(int side, double radius) {
    if (side < 1 || std::int64_t(side)*side > std::numeric_limits<int>::max() || !std::isfinite(radius) || radius < 0)
        throw std::invalid_argument("Raio deve ser finito e não negativo; lado inválido");
    const int cells = side * side;
    const int reach = static_cast<int>(std::min(std::floor(radius), double(side / 2)));
    std::vector<std::pair<int,int>> displacements;
    // Keep original cardinal order at radius 1 on L>=3 for bit-identical dynamics.
    auto add = [&](int dx, int dy) {
        if ((dx == 0 && dy == 0) || std::abs(dx) > reach || std::abs(dy) > reach) return;
        if (side % 2 == 0 && (dx == side/2 || dy == side/2)) return;
        if (std::hypot(double(dx), double(dy)) <= radius) displacements.emplace_back(dx, dy);
    };
    add(0,1); add(1,0); add(0,-1); add(-1,0);
    for (int dy = -reach; dy <= reach; ++dy) for (int dx = -reach; dx <= reach; ++dx) {
        if (std::abs(dx)+std::abs(dy) == 1) continue;
        add(dx, dy);
    }
    const auto degree = displacements.size();
    if (degree > std::size_t(std::numeric_limits<int>::max()) / cells)
        throw std::invalid_argument("Rede excede o limite de conexões CSR de 32 bits; reduza o raio");
    Neighborhood result;
    result.neighbors.resize(std::size_t(cells)*degree);
    result.offsets.resize(std::size_t(cells)+1);
    for (int cell = 0; cell < cells; ++cell) {
        result.offsets[cell] = static_cast<int>(std::size_t(cell)*degree);
        for (std::size_t j = 0; j < degree; ++j) {
            const auto [dx,dy] = displacements[j];
            const int x = (cell % side + dx + side) % side;
            const int y = (cell / side + dy + side) % side;
            result.neighbors[std::size_t(cell)*degree+j] = y*side+x;
        }
    }
    result.offsets[cells] = static_cast<int>(result.neighbors.size());
    return result;
}
// One pass of attempted undirected double-edge swaps. Not canonical Watts–Strogatz.
// Each edge is selected with probability p; rejected swaps are not retried.
inline std::uint64_t rewire_neighbors(Neighborhood& graph, double probability, std::uint64_t seed) {
    if (!std::isfinite(probability) || probability < 0 || probability > 1)
        throw std::invalid_argument("Probabilidade de reconexão deve estar em [0,1]");
    if (probability == 0) return 0;
    const int cells = static_cast<int>(graph.offsets.size() - 1);
    std::vector<std::pair<int,int>> edges;
    for (int a = 0; a < cells; ++a)
        for (int i = graph.offsets[a]; i < graph.offsets[a+1]; ++i)
            if (a < graph.neighbors[i]) edges.emplace_back(a, graph.neighbors[i]);
    if (edges.size() < 2) return 0;
    auto position = [&](int a, int b) {
        for (int i = graph.offsets[a]; i < graph.offsets[a+1]; ++i)
            if (graph.neighbors[i] == b) return i;
        return -1;
    };
    Random random;
    random.seed(seed, 0);
    std::uint64_t swaps = 0;
    for (std::size_t i = 0; i < edges.size(); ++i) {
        if (double(random.next()) * 0x1p-32 >= probability) continue;
        const auto j = random.bounded(static_cast<std::uint32_t>(edges.size()));
        const auto [a,b] = edges[i];
        auto [c,d] = edges[j];
        if (random.bounded(2)) std::swap(c,d);
        if (a==c || a==d || b==c || b==d || position(a,d)>=0 || position(c,b)>=0) continue;
        const int ab=position(a,b), ba=position(b,a), cd=position(c,d), dc=position(d,c);
        if (ab<0 || ba<0 || cd<0 || dc<0) throw std::logic_error("Rede não simétrica");
        graph.neighbors[ab]=d; graph.neighbors[dc]=a;
        graph.neighbors[cd]=b; graph.neighbors[ba]=c;
        edges[i]={a,d}; edges[j]={c,b};
        ++swaps;
    }
    return swaps;
}
inline std::uint64_t neighborhood_fingerprint(const std::vector<int>& neighbors, const std::vector<int>& offsets) {
    std::uint64_t hash = 14695981039346656037ULL;
    for (const auto* values : {&offsets, &neighbors}) {
        for (int value : *values) for (int shift=0; shift<32; shift+=8)
            hash = (hash ^ ((static_cast<std::uint32_t>(value) >> shift) & 255)) * 1099511628211ULL;
    }
    return hash;
}
} // namespace pp
