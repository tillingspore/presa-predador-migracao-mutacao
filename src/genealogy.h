#pragma once
#include "evolution.h"
#include <filesystem>
#include <memory>

namespace pp {
class Genealogy {
public:
    Genealogy(const std::filesystem::path& path, int side, RunOptions options,
              std::uint64_t seed, std::uint64_t stream);
    ~Genealogy();
    void append(const LifeEvent* events, int count, std::uint64_t observed_tick);
    void finish(std::uint64_t tick);
    void sample(int time, Counts counts);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
std::filesystem::path genealogy_path(const std::filesystem::path& directory, int run, int runs, bool results=false);
void embed_metadata(const std::filesystem::path& database, const std::filesystem::path& directory);
} // namespace pp
