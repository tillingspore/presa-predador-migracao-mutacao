#include "simulation.h"
#include "neighborhood.h"
#include "experiment.h"
#include "gpu_pacing.h"
#include "genealogy.h"
#include "../MBF/landscape.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <iomanip>
#include <sstream>
#include <exception>
#include <random>
#include <cstring>
#include <stdexcept>
#include <string>
#ifdef _OPENMP
#include <omp.h>
#endif

namespace {
struct Config {
    std::string output;
    int side = 0;
    float k = 0;
    std::vector<float> terrain;
    pp::Parameters parameters{};
    std::vector<int> neighbors, neighbor_offsets;
    std::vector<float> birth, resources;
};

int integer(const std::string& text, int minimum, const char* label) {
    std::size_t end;
    const auto value = std::stoll(text, &end);
    if (end != text.size() || value < minimum || value > std::numeric_limits<int>::max())
        throw std::runtime_error(std::string("Valor inválido: ") + label);
    return static_cast<int>(value);
}
float real(const std::string& text) {
    std::size_t end;
    const float value = std::stof(text, &end);
    if (end != text.size() || !std::isfinite(value)) throw std::runtime_error("Número real inválido");
    return value;
}
void probability(float value) {
    if (value < 0 || value > 1) throw std::runtime_error("Probabilidades devem estar em [0,1]");
}
Config load(const std::string& path, const TerrainGeneration& generation, bool independent) {
    std::ifstream input(path);
    if (!input) throw std::runtime_error("Não foi possível abrir " + path);
    std::array<std::string, 7> lines;
    for (auto& line : lines) {
        if (!std::getline(input, line)) throw std::runtime_error("Configuração requer 7 linhas");
        const auto first = line.find_first_not_of(" \t\r");
        const auto last = line.find_last_not_of(" \t\r");
        line = first == std::string::npos ? "" : line.substr(first, last - first + 1);
        if (line.empty()) throw std::runtime_error("Linha vazia na configuração");
    }
    const int side = integer(lines[2], 1, "l");
    if (side > 46340) throw std::runtime_error("Grade excede o limite de índices de 32 bits");
    Config config;
    config.output = lines[1];
    config.parameters = {side * side, real(lines[3]), real(lines[5]), real(lines[6])};
    probability(config.parameters.prey_death);
    probability(config.parameters.predator_death);
    probability(config.parameters.predator_birth);
    const float k = real(lines[4]);
    if (k < 0) throw std::runtime_error("k deve ser não negativo");
    config.side = side;
    config.k = k;
    if (independent) {
        if (k <= 0) throw std::runtime_error("Relevo normalizado requer k > 0");
        if (std::filesystem::exists(generation.directory))
            throw std::runtime_error("Experimento já existe: " + generation.directory.string());
        config.neighbors = pp::make_neighbors(side);
        return config;
    }
    config.terrain.resize(config.parameters.cells);
    if (generation.enabled()) {
        // A normalized terrain contains zero, so k=0 would make 0/0 at its minimum.
        if (k <= 0) throw std::runtime_error("Relevo normalizado requer k > 0");
        if (std::filesystem::exists(generation.directory))
            throw std::runtime_error("Experimento já existe: " + generation.directory.string());
        mbf::Generator generator(side, generation.hurst, generation.periodic);
        auto landscape = generator.generate(generation.seed, 1.0, false);
        mbf::normalize(landscape.values);
        // Preserve MBF's file ordering, as in the existing file-loading workflow.
        std::transform(landscape.values.begin(), landscape.values.end(), config.terrain.begin(),
                       [](double value) { return static_cast<float>(value); });
        if (!generation.expected_hash.empty() && terrain_fingerprint(config.terrain) != generation.expected_hash)
            throw std::runtime_error("Relevo regenerado diverge da assinatura original; simulação cancelada");
    } else {
        std::ifstream surface(lines[0]);
        if (!surface) throw std::runtime_error("Não foi possível abrir o relevo: " + lines[0]);
        for (float& resource : config.terrain)
            if (!(surface >> resource)) throw std::runtime_error("Relevo inválido/incompleto");
        surface >> std::ws;
        if (!surface.eof()) throw std::runtime_error("Relevo contém dados extras; esperado L² valores (uma coluna)");
    }
    config.birth.resize(config.parameters.cells);
    for (std::size_t cell = 0; cell < config.terrain.size(); ++cell) {
        const float resource = config.terrain[cell];
        if (!std::isfinite(resource) || resource < 0 ||
            !std::isfinite(k + resource) || k + resource <= 0)
            throw std::runtime_error("Relevo inválido ou k + recurso <= 0");
        config.birth[cell] = resource / (k + resource);
    }
    config.neighbors = pp::make_neighbors(side);
    return config;
}

std::vector<pp::Counts> run_cpu(const Config& config, pp::RunOptions options, int first, int count,
        const std::vector<std::string>& genealogy_files = {}) {
    const auto cells = std::size_t(config.parameters.cells);
    // Allocate before the parallel region so allocation failures propagate normally.
    if (cells > std::numeric_limits<std::size_t>::max() / count)
        throw std::runtime_error("Lote excede o espaço de endereços");
    std::vector<std::uint8_t> grids(cells * count);
    std::vector<pp::Counts> history(options.output && !options.sqlite_output ? options.samples() * count : 0);
    std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel for schedule(dynamic, 1)
#endif
    for (int run = 0; run < count; ++run) {
        try {
        pp::Grid grid{grids.data() + cells * run, 1};
        pp::State state;
        const auto index = static_cast<std::uint64_t>(first) + run;
        pp::initialize(grid, state, config.parameters.cells,
                       options.seed + (options.independent_terrains ? index : 0),
                       options.independent_terrains ? 0 : index);
        const float* birth = config.birth.data() + (options.independent_terrains ? cells * run : 0);
        std::vector<pp::Individual> individuals;
        pp::EvolutionState evolution;
        std::vector<pp::LifeEvent> events;
        std::unique_ptr<pp::Genealogy> genealogy;
        const auto population_seed=options.seed+(options.independent_terrains ? index : 0);
        const auto population_stream=options.independent_terrains ? 0 : index;
        if (options.evolution_enabled()) {
            individuals.resize(cells);
            pp::initialize_evolution(grid,individuals.data(),1,evolution,config.parameters.cells,options,population_seed,population_stream);
            if (options.record_events()) {
                events.resize(2*std::min<std::size_t>(cells,16384));

            }
        }
        if (options.database_enabled()) {
            auto identity_options=options;
            identity_options.replica_offset+=index;
            genealogy=std::make_unique<pp::Genealogy>(genealogy_files.at(run),config.side,identity_options,population_seed,population_stream);
        }
        if (genealogy) genealogy->sample(0,state.counts);
        if (!history.empty()) history[run] = state.counts;
        for (int t = 1; t <= options.steps; ++t) {
            if (options.evolution_enabled()) {
                const int chunk=options.record_events() ? 16384 : config.parameters.cells;
                const auto* resources=config.resources.data()+(options.independent_terrains ? std::size_t(run)*cells*options.resources : 0);
                for (int begin=0; begin<config.parameters.cells;) {
                    const int end=begin+std::min(chunk,config.parameters.cells-begin);
                    int count_events=0;
                    pp::evolution_events(grid,state,individuals.data(),1,evolution,config.parameters,options,
                        config.neighbors.data(),config.neighbor_offsets.empty()?nullptr:config.neighbor_offsets.data(),
                        resources,birth,t,begin,end,events.empty()?nullptr:events.data(),count_events);
                    if (evolution.error) throw std::runtime_error("Mutação sem proposta válida após 100000 tentativas");
                    if (genealogy) genealogy->append(events.data(),count_events,std::uint64_t(t-1)*cells+end);
                    begin=end;
                }
            } else {
            pp::sweep(grid, state, config.parameters, config.neighbors.data(), birth, 1,
                      config.neighbor_offsets.empty() ? nullptr : config.neighbor_offsets.data());
            }
            if (t % 200 == 0 || t == options.steps) {
#ifdef _OPENMP
#pragma omp critical(pp_progress)
#endif
                {
                    std::cerr << "CPU réplicas " << first + run + 1 << '-' << first + run + 1
                              << ": passo " << t << '/' << options.steps
                              << "; presas=" << state.counts.prey
                              << " predadores=" << state.counts.predators << '\n';
                }
            }
            if (options.output && (t % options.sample_every == 0 || t == options.steps)) {
                const auto sample = std::size_t(t / options.sample_every) + (t % options.sample_every != 0);
                if (!history.empty()) history[sample * count + run] = state.counts;
                if (genealogy) genealogy->sample(t,state.counts);
            }
            if (t == options.steps) break; // Avoid signed overflow for INT_MAX steps.
        }
        if (genealogy) genealogy->finish(std::uint64_t(options.steps)*cells);
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical(pp_cpu_failure)
#endif
            { if (!failure) failure=std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return history;
}
void save(const Config& config, const pp::RunOptions& options, const std::vector<pp::Counts>& history,
          int first, int count, int runs, const std::vector<std::string>& paths = {}) {
    for (int run = 0; run < count; ++run) {
        const std::string path = !paths.empty() ? paths[run] : runs == 1 ? config.output : config.output + ".run" + std::to_string(first + run) + ".csv";
        std::ofstream out(path);
        if (!out) throw std::runtime_error("Não foi possível criar " + path);
        out << "time,presa,predador\n";
        for (std::size_t sample = 0; sample < options.samples(); ++sample) {
            const auto t = std::min<std::size_t>(sample * options.sample_every, options.steps);
            const auto value = history[sample * count + run];
            out << t << ',' << value.prey << ',' << value.predators << '\n';
        }
        out.close();
        if (!out) throw std::runtime_error("Falha ao gravar " + path);
    }
}
std::filesystem::path replica_directory(const TerrainGeneration& generation, int index) {
    std::ostringstream name;
    name << "run-" << std::setw(6) << std::setfill('0') << index;
    return generation.directory / name.str();
}
void write_status(const std::filesystem::path& directory, const char* status) {
    std::ofstream out(directory / "status.txt");
    out << status << '\n';
    out.close();
    if (!out) throw std::runtime_error("Falha ao gravar estado do lote");
}
constexpr std::uint64_t resource_stride = 0x9e3779b97f4a7c15ULL;
void fill_resources(float* output, const std::vector<float>& primary, mbf::Generator* generator,
                    std::uint64_t seed, int resources) {
    const auto cells=primary.size();
    std::copy(primary.begin(),primary.end(),output);
    for (int r=1; r<resources; ++r) {
        auto field=generator->generate(seed+resource_stride*std::uint64_t(r),1.0,false);
        mbf::normalize(field.values);
        for (std::size_t cell=0; cell<cells; ++cell) output[std::size_t(r)*cells+cell]=static_cast<float>(field.values[cell]);
    }
}
void save_resources(const std::filesystem::path& directory,const float* resources,int cells,
                    int count,std::uint64_t seed,bool generated) {
    std::ofstream out(directory/"resources.json");
    if (!out) throw std::runtime_error("Falha ao gravar receita de recursos");
    out << "{\"schema\":1,\"generator\":\"mbf-resource-seed-stride-v1\",\"fields\":[";
    for (int r=0; r<count; ++r) {
        if (r) out << ',';
        const std::vector<float> values(resources+std::size_t(r)*cells,resources+std::size_t(r+1)*cells);
        out << "{\"resource\":" << r << ",\"seed\":";
        if (generated) out << '\"' << seed+resource_stride*std::uint64_t(r) << '\"'; else out << "null";
        out << ",\"fingerprint\":\"" << terrain_fingerprint(values) << "\"}";
    }
    out << "]}\n";
    out.close();
    if (!out) throw std::runtime_error("Falha ao fechar receita de recursos");
}
std::vector<std::string> prepare_terrains(Config& config, const TerrainGeneration& generation,
        pp::RunOptions options, int first, int count, bool gpu,
        const std::vector<std::unique_ptr<mbf::Generator>>& generators) {
    const auto cells = std::size_t(config.parameters.cells);
    config.birth.resize(cells * count);
    if (options.evolution_enabled()) config.resources.resize(cells*count*options.resources);
    std::vector<std::string> paths(count);
    std::exception_ptr failure;
#ifdef _OPENMP
#pragma omp parallel for num_threads(static_cast<int>(generators.size())) schedule(dynamic, 1)
#endif
    for (int run = 0; run < count; ++run) {
        try {
#ifdef _OPENMP
            const int worker = omp_get_thread_num();
#else
            const int worker = 0;
#endif
            const int index = first + run;
            auto field = generators[worker]->generate(generation.seed + index, 1.0, false);
            mbf::normalize(field.values);
            std::vector<float> resources(cells);
            for (std::size_t cell = 0; cell < cells; ++cell) {
                const float value = static_cast<float>(field.values[cell]);
                resources[cell] = value;
                config.birth[std::size_t(run) * cells + cell] = value / (config.k + value);
            }
            if (!generation.expected_hashes.empty() &&
                terrain_fingerprint(resources) != generation.expected_hashes[index])
                throw std::runtime_error("Relevo regenerado diverge na réplica " + std::to_string(index));
            TerrainGeneration individual;
            individual.directory = replica_directory(generation, index);
            individual.seed = generation.seed + index;
            individual.hurst = generation.hurst;
            individual.periodic = generation.periodic;
            auto single = options;
            single.independent_terrains = false;
            single.seed += index;
            single.replica_offset += index;
            paths[run] = archive_experiment(individual, config.side, config.k, config.parameters,
                                            resources, single, 1, 1, 1, gpu);
            if (options.evolution_enabled()) {
                auto* output=config.resources.data()+std::size_t(run)*cells*options.resources;
                fill_resources(output,resources,generators[worker].get(),individual.seed,options.resources);
                save_resources(individual.directory,output,static_cast<int>(cells),options.resources,individual.seed,true);
            }
        } catch (...) {
#ifdef _OPENMP
#pragma omp critical
#endif
            { if (!failure) failure = std::current_exception(); }
        }
    }
    if (failure) std::rethrow_exception(failure);
    return paths;
}
} // namespace

int main(int argc, char** argv) {
    try {
        std::string input = "input/input.i", backend = "auto";
        int runs = 1, batch_size = 64, threads = 0;
        std::string expected_hashes_path, expected_network_hash, genealogy_directory;
        bool radius_given = false, rewiring_given = false;
        pp::RunOptions options;
        TerrainGeneration generation;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--build-info") { std::cout << build_info() << '\n'; return 0; }
            if (arg == "--help") {
                std::cout << "Uso: pp [--input input/input.i] [--runs 1] [--steps 10000]\n"
                             "        [--seed 1] [--threads N] [--backend auto|cpu|cuda]\n"
                             "        [--batch-size 64] [--sample-every 1] [--no-output]\n"
                             "        [--generate-terrain DIRETORIO --hurst H --terrain-seed S]\n"
                             "        [--terrain-periodic] [--expected-terrain-hash HASH] [--build-info]\n"
                             "        [--terrain-per-run] [--expected-terrain-hashes ARQUIVO]\n"
                             "        [--gpu-duty-cycle 0.5] [--network grid|radial] [--neighbor-radius 1]\n"
                             "        [--rewire-probability 0] [--network-seed 1]\n"
                             "        [--resources 1..4] [--mutation-rate 0] [--mutation-sigma 0.1]\n"
                             "        [--trait-total SOMA_K] [--track-individuals] [--genealogy-dir DIR] [--output-format sqlite|csv]\n"
                             "        [--prey-move 0] [--predator-move 0]\n";
                return 0;
            }
            if (arg == "--terrain-per-run") { options.independent_terrains = true; continue; }
            if (arg == "--terrain-periodic") { generation.periodic = true; continue; }
            if (arg == "--track-individuals") { options.track_individuals=true; continue; }
            if (arg == "--no-output") { options.output = false; continue; }
            if (++i == argc) throw std::runtime_error("Falta valor para " + arg);
            const std::string value = argv[i];
            if (arg == "--input") input = value;
            else if (arg == "--generate-terrain") {
                if (value.empty()) throw std::runtime_error("Diretório de experimento vazio");
                generation.directory = value;
            }
            else if (arg == "--expected-terrain-hashes") expected_hashes_path = value;
            else if (arg == "--expected-terrain-hash") {
                if (value.size() != 16 || value.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Assinatura de relevo inválida");
                generation.expected_hash = value;
            }
            else if (arg == "--hurst") {
                std::size_t end;
                generation.hurst = std::stod(value, &end);
                if (end != value.size() || !std::isfinite(generation.hurst) ||
                    generation.hurst < 0 || generation.hurst > 1)
                    throw std::runtime_error("Hurst deve estar em [0,1]");
                generation.has_hurst = true;
            }
            else if (arg == "--terrain-seed") {
                std::size_t end;
                if (value.empty() || value.find_first_not_of("0123456789", value[0] == '-' ? 1 : 0) != std::string::npos)
                    throw std::runtime_error("Semente do relevo inválida");
                generation.seed = value[0] == '-' ? static_cast<std::uint64_t>(std::stoll(value, &end))
                                                : std::stoull(value, &end);
                if (end != value.size()) throw std::runtime_error("Semente do relevo inválida");
                generation.has_seed = true;
            }
            else if (arg == "--network") {
                if (value != "grid" && value != "radial") throw std::runtime_error("Rede deve ser grid ou radial");
                options.radial = value == "radial";
            }
            else if (arg == "--neighbor-radius") {
                std::size_t end;
                options.neighbor_radius = std::stod(value, &end);
                if (end != value.size() || !std::isfinite(options.neighbor_radius) || options.neighbor_radius < 0)
                    throw std::runtime_error("Raio deve ser finito e não negativo");
                radius_given = true;
            }
            else if (arg == "--rewire-probability") {
                std::size_t end;
                options.rewire_probability = std::stod(value, &end);
                if (end != value.size() || !std::isfinite(options.rewire_probability) || options.rewire_probability < 0 || options.rewire_probability > 1)
                    throw std::runtime_error("Reconexão deve estar em [0,1]");
                rewiring_given = true;
            }
            else if (arg == "--network-seed") {
                std::size_t end;
                if (value.empty() || value.find_first_not_of("0123456789") != std::string::npos)
                    throw std::runtime_error("Semente da rede inválida");
                options.network_seed = std::stoull(value, &end);
                if (end != value.size()) throw std::runtime_error("Semente da rede inválida");
                rewiring_given = true;
            }
            else if (arg == "--expected-network-hash") expected_network_hash = value;
            else if (arg == "--prey-move" || arg == "--predator-move") {
                const float rate=real(value); probability(rate);
                if (arg=="--prey-move") options.prey_move=rate; else options.predator_move=rate;
            }
            else if (arg == "--resources") options.resources=integer(value,1,"resources");
            else if (arg == "--experiment-id") {
                if (value.size()!=36) throw std::runtime_error("UUID de experimento inválido");
                for (std::size_t j=0;j<value.size();++j) {
                    const bool dash=j==8 || j==13 || j==18 || j==23;
                    if (dash ? value[j]!='-' : std::string("0123456789abcdef").find(value[j])==std::string::npos)
                        throw std::runtime_error("UUID de experimento inválido");
                }
                if (value[14]!='4' || std::string("89ab").find(value[19])==std::string::npos)
                    throw std::runtime_error("Esperado UUID v4");
                std::memcpy(options.experiment_id,value.c_str(),37);
            }
            else if (arg == "--replica-offset") {
                if (value.empty() || value.find_first_not_of("0123456789")!=std::string::npos)
                    throw std::runtime_error("Índice de réplica inválido");
                options.replica_offset=std::stoull(value);
            }
            else if (arg == "--output-format") {
                if (value!="sqlite" && value!="csv") throw std::runtime_error("Formato deve ser sqlite ou csv");
                options.sqlite_output=value=="sqlite";
            }
            else if (arg == "--genealogy-dir") genealogy_directory=value;
            else if (arg == "--mutation-rate" || arg == "--mutation-sigma" || arg == "--trait-total") {
                std::size_t end;
                const double number=std::stod(value,&end);
                if (end!=value.size() || !std::isfinite(number) || number<0) throw std::runtime_error("Parâmetro evolutivo inválido");
                if (arg=="--mutation-rate") { if (number>1) throw std::runtime_error("Taxa de mutação fora de [0,1]"); options.mutation_rate=static_cast<float>(number); }
                else if (arg=="--mutation-sigma") options.mutation_sigma=number;
                else { if (number<=0) throw std::runtime_error("Soma dos K deve ser positiva"); options.trait_total=number; }
            }
            else if (arg == "--gpu-duty-cycle") {
                std::size_t end;
                options.gpu_duty_cycle = std::stod(value, &end);
                if (end != value.size() || !pp::valid_gpu_duty_cycle(options.gpu_duty_cycle))
                    throw std::runtime_error("--gpu-duty-cycle deve estar em [0.01,1]");
            }
            else if (arg == "--backend") backend = value;
            else if (arg == "--runs") runs = integer(value, 1, "runs");
            else if (arg == "--steps") options.steps = integer(value, 0, "steps");
            else if (arg == "--threads") threads = integer(value, 1, "threads");
            else if (arg == "--batch-size") batch_size = integer(value, 1, "batch-size");
            else if (arg == "--sample-every") options.sample_every = integer(value, 1, "sample-every");
            else if (arg == "--seed") {
                std::size_t end;
                if (value.empty() || value[0] == '-') throw std::runtime_error("Seed inválida");
                options.seed = std::stoull(value, &end);
                if (end != value.size()) throw std::runtime_error("Seed inválida");
            } else throw std::runtime_error("Opção desconhecida: " + arg);
        }
        if (options.replica_offset>std::uint64_t(INT64_MAX)-std::uint64_t(runs-1))
            throw std::runtime_error("Índices de réplica excedem int64");
        if (!options.experiment_id[0]) {
            // Identity entropy is independent of all simulation/terrain RNGs.
            std::random_device entropy;
            unsigned char bytes[16];
            for (auto& byte:bytes) byte=static_cast<unsigned char>(entropy());
            bytes[6]=(bytes[6]&15)|64; bytes[8]=(bytes[8]&63)|128;
            const char* hex="0123456789abcdef"; int pos=0;
            for (int j=0;j<16;++j) {
                if (j==4 || j==6 || j==8 || j==10) options.experiment_id[pos++]='-';
                options.experiment_id[pos++]=hex[bytes[j]>>4]; options.experiment_id[pos++]=hex[bytes[j]&15];
            }
        }
        if (generation.enabled() && (!generation.has_hurst || !generation.has_seed))
            throw std::runtime_error("Geração requer --hurst e --terrain-seed explícitos");
        if (!generation.enabled() && (generation.has_hurst || generation.has_seed || generation.periodic || !generation.expected_hash.empty()))
            throw std::runtime_error("Opções de relevo requerem --generate-terrain DIRETORIO");
        if (options.independent_terrains && (!generation.enabled() || !generation.expected_hash.empty()))
            throw std::runtime_error("--terrain-per-run requer geração e não aceita uma assinatura única");
        if (!expected_hashes_path.empty()) {
            if (!options.independent_terrains) throw std::runtime_error("Lista de assinaturas requer --terrain-per-run");
            std::ifstream hashes(expected_hashes_path);
            if (!hashes) throw std::runtime_error("Não foi possível abrir as assinaturas");
            std::string value;
            while (hashes >> value) {
                if (value.size() != 16 || value.find_first_not_of("0123456789abcdef") != std::string::npos)
                    throw std::runtime_error("Assinatura de relevo inválida");
                generation.expected_hashes.push_back(value);
                if (generation.expected_hashes.size() > static_cast<std::size_t>(runs)) break;
            }
            if (generation.expected_hashes.size() != static_cast<std::size_t>(runs))
                throw std::runtime_error("Número de assinaturas diferente do número de réplicas");
        }
        if (options.resources>pp::max_resources) throw std::runtime_error("resources deve estar entre 1 e 4");
        if (options.mutation_rate>0 && options.resources<2) throw std::runtime_error("Mutação requer pelo menos dois recursos");
        if (options.resources>1 && !generation.enabled()) throw std::runtime_error("Múltiplos recursos requerem relevo gerado");
        if (options.database_enabled() && !generation.enabled() && genealogy_directory.empty())
            throw std::runtime_error("Rastreamento requer --genealogy-dir ou --generate-terrain");
        if ((radius_given || rewiring_given) && !options.radial) throw std::runtime_error("Opções de raio/reconexão requerem --network radial");
        if (backend != "auto" && backend != "cpu" && backend != "cuda")
            throw std::runtime_error("Backend deve ser auto, cpu ou cuda");
#ifdef _OPENMP
        if (threads) omp_set_num_threads(threads);
#else
        if (threads > 1) throw std::runtime_error("Recompile com OpenMP para usar múltiplas threads");
#endif
        if (generation.enabled()) (void) build_info();
        bool gpu = false;
#ifdef PP_CUDA
        // Small ensembles usually cannot occupy a GPU efficiently.
        if (backend == "cuda" || (backend == "auto" && std::min(runs, batch_size) >= 256))
            gpu = pp::cuda_available();
#endif
        if (backend == "cuda" && !gpu)
            throw std::runtime_error("CUDA indisponível: verifique o build CUDA, a GPU e o driver NVIDIA");
        auto config = load(input, generation, options.independent_terrains);
        if (std::size_t(config.parameters.cells)*options.resources>std::size_t(std::numeric_limits<int>::max()))
            throw std::runtime_error("Número de sítios × recursos excede o limite suportado");
        if (options.trait_total==0) options.trait_total=double(config.k)*options.resources;
        if (options.evolution_enabled() && !(options.trait_total>0)) throw std::runtime_error("Evolução requer K inicial positivo");
        if (options.resources==1 && options.trait_total!=double(config.k))
            throw std::runtime_error("Com um recurso, trait-total deve ser igual ao K da configuração");
        if (options.evolution_enabled() && !options.independent_terrains) {
            config.resources.resize(std::size_t(config.parameters.cells)*options.resources);
            std::unique_ptr<mbf::Generator> generator;
            if (options.resources>1) generator=std::make_unique<mbf::Generator>(config.side,generation.hurst,generation.periodic);
            fill_resources(config.resources.data(),config.terrain,generator.get(),generation.seed,options.resources);
        }

        if (options.radial) {
            auto network = pp::radial_neighbors(config.side, options.neighbor_radius);
            options.network_swaps = pp::rewire_neighbors(network, options.rewire_probability, options.network_seed);
            config.neighbors = std::move(network.neighbors);
            config.neighbor_offsets = std::move(network.offsets);
        }
        options.network_hash = pp::neighborhood_fingerprint(config.neighbors, config.neighbor_offsets);
        if (!expected_network_hash.empty() && expected_network_hash != std::to_string(options.network_hash))
            throw std::runtime_error("Assinatura da rede regenerada diverge do original");
        std::cerr << "Rede: " << (options.radial ? "radial" : "grid")
                  << "; raio=" << options.neighbor_radius
                  << "; grau=" << config.neighbors.size() / config.parameters.cells
                  << "; conexões direcionadas=" << config.neighbors.size()
                  << "; fingerprint=" << options.network_hash << '\n';
        std::cerr << "Reconexão: p=" << options.rewire_probability << "; semente=" << options.network_seed
                  << "; trocas aceitas=" << options.network_swaps << '\n';


        if (options.evolution_enabled()) std::cerr << "Evolução: recursos=" << options.resources
            << "; mutação=" << options.mutation_rate << "; sigma=" << options.mutation_sigma
            << "; soma K=" << options.trait_total << "; movimento presa=" << options.prey_move
            << "; movimento predador=" << options.predator_move
            << "; SQLite=" << (options.database_enabled()?"sim":"não") << '\n';
        int actual_threads = 1;
#ifdef _OPENMP
        actual_threads = omp_get_max_threads();
#endif
        batch_size = std::min(batch_size, runs);
#ifdef PP_CUDA
        std::unique_ptr<pp::CudaBatch> cuda;
        if (gpu) {
            cuda = std::make_unique<pp::CudaBatch>(config.parameters, config.neighbors, options, batch_size, config.neighbor_offsets);
            if (cuda->capacity() < batch_size)
                std::cerr << "Lote CUDA reduzido de " << batch_size << " para " << cuda->capacity() << " por memória\n";
            batch_size = cuda->capacity();
        }
#endif
        const auto start = std::chrono::steady_clock::now();
        std::vector<std::unique_ptr<mbf::Generator>> generators;
        if (options.independent_terrains) {
            // FFTW plans must be constructed/destroyed serially. Execution uses private workspaces.
            const int workers = std::min(actual_threads, batch_size);
            for (int worker = 0; worker < workers; ++worker)
                generators.push_back(std::make_unique<mbf::Generator>(config.side, generation.hurst, generation.periodic));
            const auto parent = std::filesystem::absolute(generation.directory);
            if (parent.string().find_first_of("\r\n") != std::string::npos)
                throw std::runtime_error("Diretório não pode conter quebras de linha");
            std::filesystem::create_directories(parent.parent_path());
            if (!std::filesystem::create_directory(parent)) throw std::runtime_error("Lote já existe");
            write_status(parent, "running");
        } else if (generation.enabled()) {
            config.output = archive_experiment(generation, config.side, config.k, config.parameters,
                                               config.terrain, options, runs, batch_size, actual_threads, gpu);
            std::cerr << "Metadados salvos (sem arquivo de relevo) em " << generation.directory.string() << '\n';
        }
        if (options.evolution_enabled() && !options.independent_terrains) {
            const auto directory=generation.enabled()?generation.directory:std::filesystem::path(genealogy_directory);
            std::filesystem::create_directories(directory);
            save_resources(directory,config.resources.data(),config.parameters.cells,options.resources,generation.seed,generation.enabled());
        }
        std::vector<float>().swap(config.terrain);
        try {
            for (int first = 0; first < runs;) {
                const int count = std::min(batch_size, runs - first);
                std::vector<std::string> paths;
                if (options.independent_terrains) {
                    std::cerr << "Preparando relevos das réplicas " << first + 1 << '-' << first + count
                              << '/' << runs << '\n';
                    paths = prepare_terrains(config, generation, options, first, count, gpu, generators);
                }
                std::cerr << "Executando " << (gpu ? "CUDA" : "CPU") << ": réplicas " << first + 1
                          << '-' << first + count << '/' << runs << "; passos: " << options.steps;
                if (gpu) std::cerr << "; atividade média alvo: " << options.gpu_duty_cycle * 100 << '%';
                std::cerr << '\n';
                std::vector<std::string> genealogy_files;
                if (options.database_enabled()) for (int run=0; run<count; ++run) {
                    const auto directory=options.independent_terrains ? replica_directory(generation,first+run) :
                        generation.enabled()?generation.directory:std::filesystem::path(genealogy_directory);
                    genealogy_files.push_back(pp::genealogy_path(directory,options.independent_terrains?0:first+run,
                                                               options.independent_terrains?1:runs,options.sqlite_output).string());
                }
                std::vector<pp::Counts> history;
#ifdef PP_CUDA
                if (gpu) history = cuda->run(config.birth, first, count, config.resources, genealogy_files);
                else
#endif
                    history = run_cpu(config, options, first, count, genealogy_files);
                if (options.output && !options.sqlite_output) save(config, options, history, first, count, runs, paths);
                if (options.independent_terrains) {
                    for (int run = 0; run < count; ++run) {
                        TerrainGeneration individual;
                        individual.directory = replica_directory(generation, first + run);
                        auto single = options;
                        single.seed += first + run;
                        single.replica_offset += first + run;
                        complete_experiment(individual, single, 1);
                    }
                    std::cerr << "Lote: " << first + count << '/' << runs << " réplicas concluídas\n";
                }
                first += count;
            }
            if (options.independent_terrains) write_status(generation.directory, "complete");
            else if (generation.enabled()) complete_experiment(generation, options, runs);
        } catch (...) {
            if (options.independent_terrains) write_status(generation.directory, "failed");
            throw;
        }
        const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "Backend: " << (gpu ? "cuda" : "cpu") << "; simulações: " << runs
                  << "; segundos: " << seconds << "; simulações/s: " << runs / seconds << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Erro: " << error.what() << '\n';
        return 1;
    }
}
