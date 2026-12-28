#pragma once

#include "simulation.h"
#include <filesystem>
#include <string>
#include <vector>

struct TerrainGeneration {
    std::filesystem::path directory;
    std::string expected_hash;
    std::vector<std::string> expected_hashes;
    double hurst = 0;
    std::uint64_t seed = 0;
    bool has_hurst = false, has_seed = false, periodic = false;
    bool enabled() const { return !directory.empty(); }
};

// Creates a new archive; refuses an existing directory. Returns the CSV path.
std::string archive_experiment(const TerrainGeneration& generation, int side, float k,
                               pp::Parameters parameters, const std::vector<float>& terrain,
                               pp::RunOptions options, int runs, int batch_size,
                               int threads, bool gpu);
std::string terrain_fingerprint(const std::vector<float>& terrain);
std::string build_info();
void complete_experiment(const TerrainGeneration& generation, pp::RunOptions options, int runs);
