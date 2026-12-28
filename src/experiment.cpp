#include "experiment.h"
#include "genealogy.h"

#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <map>
#include <link.h>
#include <fftw3.h>

namespace fs = std::filesystem;
namespace {
constexpr std::uint64_t offset = 14695981039346656037ULL;
void add(std::uint64_t& hash, unsigned char byte) { hash = (hash ^ byte) * 1099511628211ULL; }
std::string hex(std::uint64_t hash) {
    std::ostringstream out;
    out << std::hex << std::setfill('0') << std::setw(16) << hash;
    return out.str();
}
std::string file_fingerprint(const fs::path& path) {
    std::ifstream input(path, std::ios::binary);
    if (!input) throw std::runtime_error("Não foi possível identificar " + path.string());
    std::uint64_t hash = offset;
    char buffer[65536];
    while (input.read(buffer, sizeof buffer) || input.gcount())
        for (std::streamsize i = 0; i < input.gcount(); ++i) add(hash, static_cast<unsigned char>(buffer[i]));
    if (!input.eof()) throw std::runtime_error("Falha ao identificar " + path.string());
    return hex(hash);
}
void write(const fs::path& path, const std::string& text) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Não foi possível criar " + path.string());
    out << text;
    out.close();
    if (!out) throw std::runtime_error("Falha ao gravar " + path.string());
}
std::string json_string(const std::string& value) {
    std::ostringstream out;
    out << '"';
    for (unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << char(c);
        else if (c < 32) out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << int(c);
        else out << char(c);
    }
    out << '"';
    return out.str();
}
int libraries(dl_phdr_info* info, std::size_t, void* data) {
    // Collect paths only here; exceptions must not propagate through the C callback.
    auto* paths = static_cast<std::vector<std::string>*>(data);
    try {
        if (info->dlpi_name && info->dlpi_name[0] == '/') paths->emplace_back(info->dlpi_name);
    } catch (...) { return 1; }
    return 0;
}
} // namespace

std::string terrain_fingerprint(const std::vector<float>& terrain) {
    static_assert(sizeof(float) == 4 && std::numeric_limits<float>::is_iec559);
    std::uint64_t hash = offset;
    for (float value : terrain) {
        std::uint32_t bits;
        std::memcpy(&bits, &value, sizeof bits);
        for (int shift = 0; shift < 32; shift += 8) add(hash, (bits >> shift) & 255);
    }
    return hex(hash);
}
std::string collect_build_info() {
    std::vector<std::string> paths;
    if (dl_iterate_phdr(libraries, &paths)) throw std::runtime_error("Falha ao listar bibliotecas");
    std::map<std::string, std::string> dependencies;
    for (const auto& path : paths) dependencies[fs::canonical(path).string()] = file_fingerprint(path);
    std::ostringstream out;
    out << "{\"engine\": \"pp-mbf-2\", \"fingerprint_algorithm\": \"fnv1a64\","
        << " \"executable\": " << json_string(file_fingerprint("/proc/self/exe"))
        << ", \"compiler\": " << json_string(__VERSION__)
        << ", \"fftw\": " << json_string(fftw_version) << ", \"libraries\": {";
    bool first = true;
    for (const auto& entry : dependencies) {
        if (!first) out << ',';
        first = false;
        out << json_string(entry.first) << ':' << json_string(entry.second);
    }
    out << "}, \"capabilities\": {\"independent_terrain_batch\": true, \"gpu_duty_cycle\": true, \"radial_network\": true, \"radial_rewiring\": true, \"mutation_tradeoff\": true, \"individual_history\": true, \"individual_movement\": true, \"sqlite_results\": true, \"global_identity\": true}}";
    return out.str();
}

std::string build_info() {
    static const std::string identity = collect_build_info();
    return identity;
}

std::string archive_experiment(const TerrainGeneration& g, int side, float k,
                               pp::Parameters p, const std::vector<float>& terrain,
                               pp::RunOptions options, int runs, int batch_size,
                               int threads, bool gpu) {
    const auto identity = build_info();
    const auto directory = fs::absolute(g.directory).lexically_normal();
    if (directory.string().find_first_of("\r\n") != std::string::npos)
        throw std::runtime_error("O diretório não pode conter quebras de linha");
    if (fs::exists(directory)) throw std::runtime_error("Experimento já existe: " + directory.string());
    fs::create_directories(directory.parent_path());
    if (!fs::create_directory(directory)) throw std::runtime_error("Experimento já existe: " + directory.string());
    std::ostringstream manifest;
    manifest << std::setprecision(17)
        << "{\n  \"schema\": 2,\n  \"engine\": \"pp-mbf-2\",\n  \"build\": " << identity << ",\n"
        << "  \"terrain\": {\"side\": " << side
        << ", \"hurst\": " << g.hurst << ", \"seed\": \"" << g.seed
        << "\", \"alpha\": 1, \"normalized\": true, \"periodic\": " << (g.periodic ? "true" : "false")
        << ", \"rng\": \"std::mt19937_64\", \"storage\": \"regenerate-from-metadata\","
        << " \"fingerprint\": " << json_string(terrain_fingerprint(terrain))
        << ", \"fingerprint_format\": \"fnv1a64-float32-little-endian\"},\n"
        << "  \"biology\": {\"prey_death\": " << p.prey_death << ", \"k\": " << k
        << ", \"predator_death\": " << p.predator_death << ", \"predator_birth\": " << p.predator_birth << "},\n"
        << "  \"simulation\": {\"seed\": \"" << options.seed << "\", \"runs\": " << runs
        << ", \"experiment_id\": " << json_string(options.experiment_id)
        << ", \"replica_offset\": " << options.replica_offset
        << ", \"steps\": " << options.steps << ", \"sample_every\": " << options.sample_every
        << ", \"batch_size\": " << batch_size << ", \"threads\": " << threads
        << ", \"gpu_duty_cycle\": " << options.gpu_duty_cycle
        << ", \"network\": \"" << (options.radial ? "radial" : "grid") << "\""
        << ", \"neighbor_radius\": " << options.neighbor_radius
        << ", \"rewire_probability\": " << options.rewire_probability
        << ", \"network_seed\": \"" << options.network_seed << "\""
        << ", \"network_swaps\": " << options.network_swaps

        << ", \"network_hash\": \"" << options.network_hash << "\""
        << ", \"network_generator\": \"periodic-euclidean-swaps-v1\""

;
    if (options.sqlite_output) manifest << ", \"output_format\": \"sqlite\"";
    if (options.evolution_enabled()) {
        manifest << ", \"resources\": " << options.resources
                 << ", \"mutation_rate\": " << options.mutation_rate
                 << ", \"prey_move\": " << options.prey_move
                 << ", \"predator_move\": " << options.predator_move

                 << ", \"mutation_sigma\": " << options.mutation_sigma
                 << ", \"trait_total\": " << options.trait_total
                 << ", \"track_individuals\": " << (options.track_individuals?"true":"false")
                 << ", \"mutation_model\": \"prey-monod-proportional-truncated-v1\""
                 << ", \"mutation_rng\": \"PCG32-seed-xor-9e3779b97f4a7c15-BoxMuller-double\"";
    }
    manifest
        << ", \"backend\": \"" << (gpu ? "cuda" : "cpu") << "\", \"output\": " << (options.output ? "true" : "false")
        << ", \"rng\": \"PCG32\", \"replicate_stream\": \"zero-based run index\"},\n"
        << "  \"terrain_policy\": \"one shared terrain for all replicates\"\n}\n";
    write(directory / "experiment.json", manifest.str());
    write(directory / "status.txt", "running\n");
    return (directory / "population.csv").string();
}
void complete_experiment(const TerrainGeneration& g, pp::RunOptions options, int runs) {
    // One compact record per simulation, referring to the shared recipe.
    std::ofstream records(g.directory / "replicates.tmp");
    if (!records) throw std::runtime_error("Falha ao criar metadados das réplicas");
    for (int run = 0; run < runs; ++run) {
        records << "{\"run\":" << run << ",\"experiment_id\":" << json_string(options.experiment_id)
                << ",\"replica_id\":" << options.replica_offset+run << ",\"population_seed\":\"" << options.seed
                << "\",\"rng_stream\":" << run << ",\"experiment\":\"experiment.json\",\"csv_fnv1a64\":";
        if (options.output && !options.sqlite_output) {
            const auto name = runs == 1 ? "population.csv" : "population.csv.run" + std::to_string(run) + ".csv";
            records << json_string(file_fingerprint(g.directory / name));
        } else records << "null";
        if (options.evolution_enabled()) records << ",\"resources_fnv1a64\":" << json_string(file_fingerprint(g.directory/"resources.json"));
        if (options.database_enabled()) {
            const auto db=pp::genealogy_path(g.directory,run,runs,options.sqlite_output);
            if (options.sqlite_output) pp::embed_metadata(db,g.directory);
            records << (options.sqlite_output?",\"results_fnv1a64\":":",\"individuals_fnv1a64\":") << json_string(file_fingerprint(db));
        }
        records << "}\n";
    }
    records.close();
    if (!records) throw std::runtime_error("Falha ao gravar metadados das réplicas");
    fs::rename(g.directory / "replicates.tmp", g.directory / "replicates.jsonl");
    write(g.directory / "status.tmp", "complete\n");
    fs::rename(g.directory / "status.tmp", g.directory / "status.txt");
}
