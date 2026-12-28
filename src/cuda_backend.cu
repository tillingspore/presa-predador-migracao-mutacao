#include "simulation.h"
#include "gpu_pacing.h"
#include "genealogy.h"
#include <chrono>
#include <thread>
#include <iostream>
#include <cuda_runtime.h>
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>

namespace pp {
namespace {
void check(cudaError_t error) {
    if (error != cudaSuccess) throw std::runtime_error(std::string("CUDA: ") + cudaGetErrorString(error));
}
void pace(std::chrono::steady_clock::time_point& begin, double fraction) {
    check(cudaDeviceSynchronize());
    const auto work = std::chrono::steady_clock::now() - begin;
    std::this_thread::sleep_for(gpu_rest_time(work, fraction));
    begin = std::chrono::steady_clock::now();
}
template<class T> class DeviceBuffer {
public:
    T* data = nullptr;
    void allocate(std::size_t count) {
        if (count > std::numeric_limits<std::size_t>::max() / sizeof(T))
            throw std::runtime_error("Buffer CUDA excede o espaço de endereços");
        if (count) check(cudaMalloc(reinterpret_cast<void**>(&data), count * sizeof(T)));
    }
    ~DeviceBuffer() { if (data) cudaFree(data); }
    DeviceBuffer() = default;
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
};
__global__ void initialize_batch(std::uint8_t* grids, State* states, Counts* history,
                                 Parameters p, RunOptions options, int first, int count,
                                 int capacity, int active) {
    if (threadIdx.x >= active) return;
    const int run = blockIdx.x * active + threadIdx.x;
    if (run >= count) return;
    State state;
    const auto index = static_cast<std::uint64_t>(first) + run;
    initialize({grids + run, std::size_t(capacity)}, state, p.cells,
               options.seed + (options.independent_terrains ? index : 0),
               options.independent_terrains ? 0 : index);
    states[run] = state;
    if (history) history[run] = state.counts;
}
// Tiled transpose: contiguous host per-replica terrains -> interleaved GPU storage.
__global__ void transpose_birth(const float* source, float* target, int cells, int count, int capacity, int tiles_x) {
    __shared__ float tile[16][17];
    const int tile_x = blockIdx.x % tiles_x;
    const int tile_y = blockIdx.x / tiles_x;
    const int cell = tile_x * 16 + threadIdx.x;
    const int run = tile_y * 16 + threadIdx.y;
    if (cell < cells && run < count) tile[threadIdx.y][threadIdx.x] = source[std::size_t(run) * cells + cell];
    __syncthreads();
    const int out_cell = tile_x * 16 + threadIdx.y;
    const int out_run = tile_y * 16 + threadIdx.x;
    if (out_cell < cells && out_run < count)
        target[std::size_t(out_cell) * capacity + out_run] = tile[threadIdx.x][threadIdx.y];
}
__global__ void advance_batch(std::uint8_t* grids, State* states, Counts* history,
                              Parameters p, const int* neighbors, const int* offsets, const float* birth,
                              RunOptions options, int count, int capacity, int active,
                              int begin, int end) {
    if (threadIdx.x >= active) return;
    const int run = blockIdx.x * active + threadIdx.x;
    if (run >= count) return;
    State state = states[run];
    const Grid grid{grids + run, std::size_t(capacity)};
    const float* resources = birth + (options.independent_terrains ? run : 0);
    const auto stride = options.independent_terrains ? std::size_t(capacity) : 1;
    for (int step = begin; step < end; ++step) {
        sweep(grid, state, p, neighbors, resources, stride, offsets);
        const int t = step + 1;
        if (history && (t % options.sample_every == 0 || t == options.steps)) {
            const auto sample = std::size_t(t / options.sample_every) + (t % options.sample_every != 0);
            history[sample * capacity + run] = state.counts;
        }
    }
    states[run] = state;
}
__global__ void initialize_genomes(std::uint8_t* grids,Individual* individuals,EvolutionState* states,
        Parameters p,RunOptions options,int first,int count,int capacity,int active) {
    if (threadIdx.x>=active) return;
    const int run=blockIdx.x*active+threadIdx.x;
    if (run>=count) return;
    const auto index=static_cast<std::uint64_t>(first)+run;
    EvolutionState state;
    initialize_evolution({grids+run,std::size_t(capacity)},individuals+run,capacity,state,p.cells,options,
        options.seed+(options.independent_terrains?index:0),options.independent_terrains?0:index);
    states[run]=state;
}
__global__ void advance_genomes(std::uint8_t* grids,State* states,Individual* individuals,
        EvolutionState* evolution,Counts* history,Parameters p,RunOptions options,
        const int* neighbors,const int* offsets,const float* resources,const float* birth,
        LifeEvent* events,int* event_counts,int event_capacity,int count,int capacity,int active,
        int step,int begin,int end) {
    if (threadIdx.x>=active) return;
    const int run=blockIdx.x*active+threadIdx.x;
    if (run>=count) return;
    auto state=states[run]; auto genetics=evolution[run];
    int emitted=0;
    evolution_events({grids+run,std::size_t(capacity)},state,individuals+run,capacity,genetics,p,options,
        neighbors,offsets,resources+run,birth+(options.independent_terrains?run:0),step,begin,end,
        events?events+std::size_t(run)*event_capacity:nullptr,emitted,options.independent_terrains?capacity:1);
    states[run]=state; evolution[run]=genetics;
    event_counts[run]=genetics.error ? -1 : emitted;
    if (history && end==p.cells && (step%options.sample_every==0 || step==options.steps)) {
        const auto sample=std::size_t(step/options.sample_every)+(step%options.sample_every!=0);
        history[sample*capacity+run]=state.counts;
    }
}
} // namespace

struct CudaBatch::Impl {
    Parameters p;
    RunOptions options;
    int capacity, multiprocessors;
    bool shared_uploaded = false;
    DeviceBuffer<std::uint8_t> grids;
    DeviceBuffer<State> states;
    DeviceBuffer<Counts> history;
    DeviceBuffer<int> neighbors, offsets;
    DeviceBuffer<float> birth, staging, resources, resource_staging;
    DeviceBuffer<Individual> individuals;
    DeviceBuffer<EvolutionState> evolution;
    DeviceBuffer<LifeEvent> events;
    DeviceBuffer<int> event_counts;
    int event_capacity=0;
    Impl(Parameters parameters, const std::vector<int>& topology, RunOptions run_options, int requested, const std::vector<int>& host_offsets)
        : p(parameters), options(run_options) {
        if (!valid_gpu_duty_cycle(options.gpu_duty_cycle)) throw std::invalid_argument("GPU duty cycle inválido");
        auto setup_begin = std::chrono::steady_clock::now();
        if (requested < 1) throw std::invalid_argument("Lote CUDA vazio");
        int device;
        cudaDeviceProp properties{};
        check(cudaGetDevice(&device));
        check(cudaGetDeviceProperties(&properties, device));
        multiprocessors = std::max(1, properties.multiProcessorCount);
        std::size_t free, total;
        check(cudaMemGetInfo(&free, &total));
        const auto samples = options.output && (!options.sqlite_output || !options.evolution_enabled()) ? options.samples() : 0;
        const auto cells = std::size_t(p.cells);
        const auto fixed = (topology.size() + host_offsets.size()) * sizeof(int) + (options.independent_terrains ? 0 : cells * sizeof(float));
        auto per_run = cells * (sizeof(std::uint8_t) + (options.independent_terrains ? 2 * sizeof(float) : 0))
                           + sizeof(State) + samples * sizeof(Counts);
        if (options.evolution_enabled()) {
            event_capacity=options.record_events() ? 2*std::min(p.cells,16384) : 0;
            per_run+=cells*(sizeof(Individual)+2*sizeof(float)*options.resources)+sizeof(EvolutionState)+sizeof(int)
                     +std::size_t(event_capacity)*sizeof(LifeEvent);
        }
        const auto budget = free - free / 5; // Leave headroom for the driver/other allocations.
        if (budget <= fixed || (budget - fixed) / per_run == 0)
            throw std::runtime_error("Memória CUDA insuficiente até para uma réplica");
        capacity = static_cast<int>(std::min<std::size_t>(requested, (budget - fixed) / per_run));
        if (options.evolution_enabled()) {
            individuals.allocate(cells*capacity); evolution.allocate(capacity); event_counts.allocate(capacity);
            resources.allocate(cells*options.resources*capacity); resource_staging.allocate(cells*options.resources*capacity);
            events.allocate(std::size_t(event_capacity)*capacity);
        }
        grids.allocate(cells * capacity);
        states.allocate(capacity);
        history.allocate(samples * capacity);
        neighbors.allocate(topology.size());
        offsets.allocate(host_offsets.size());
        birth.allocate(cells * (options.independent_terrains ? capacity : 1));
        staging.allocate(options.independent_terrains ? cells * capacity : 0);
        if (!topology.empty()) check(cudaMemcpy(neighbors.data, topology.data(), topology.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (!host_offsets.empty()) check(cudaMemcpy(offsets.data, host_offsets.data(), host_offsets.size() * sizeof(int), cudaMemcpyHostToDevice));
        if (options.gpu_duty_cycle < 1) pace(setup_begin, options.gpu_duty_cycle);
    }
};

bool cuda_available() {
    int count = 0;
    return cudaGetDeviceCount(&count) == cudaSuccess && count > 0;
}
CudaBatch::CudaBatch(Parameters p, const std::vector<int>& neighbors, RunOptions options, int capacity, const std::vector<int>& offsets)
    : impl_(std::make_unique<Impl>(p, neighbors, options, capacity, offsets)) {}
CudaBatch::~CudaBatch() = default;
int CudaBatch::capacity() const { return impl_->capacity; }
std::vector<Counts> CudaBatch::run(const std::vector<float>& input, int first, int count,
        const std::vector<float>& host_resources,const std::vector<std::string>& genealogy_files) {
    auto& b = *impl_;
    auto phase_begin = std::chrono::steady_clock::now();
    const bool limited = b.options.gpu_duty_cycle < 1;
    if (count < 1 || count > b.capacity || first < 0)
        throw std::invalid_argument("Lote CUDA fora dos limites");
    const auto expected = std::size_t(b.p.cells) * (b.options.independent_terrains ? count : 1);
    if (input.size() != expected) throw std::invalid_argument("Dimensão do relevo CUDA inválida");
    if (b.options.independent_terrains) {
        check(cudaMemcpy(b.staging.data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        const int tiles_x = (b.p.cells - 1) / 16 + 1;
        const auto tiles = std::size_t(tiles_x) * ((count - 1) / 16 + 1);
        if (tiles > 2147483647ULL) throw std::runtime_error("Lote excede o limite de lançamento CUDA");
        transpose_birth<<<static_cast<unsigned>(tiles), dim3(16, 16)>>>(
            b.staging.data, b.birth.data, b.p.cells, count, b.capacity, tiles_x);
        check(cudaGetLastError());
    } else if (!b.shared_uploaded) {
        check(cudaMemcpy(b.birth.data, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice));
        b.shared_uploaded = true;
    }
    // Spread small ensembles across SMs instead of placing all replicas in one block.
    // This is a launch heuristic, not a guarantee of a GPU speedup for few replicas.
    int active = 1;
    while (active < 128 && count / (active * 2) >= b.multiprocessors * 2) active *= 2;
    const int blocks = (count - 1) / active + 1;
    const int threads = std::max(32, active);
    initialize_batch<<<blocks, threads>>>(b.grids.data, b.states.data, b.history.data, b.p, b.options,
                                          first, count, b.capacity, active);
    check(cudaGetLastError());
    std::vector<std::unique_ptr<Genealogy>> genealogy;
    if (b.options.evolution_enabled()) {
        const std::size_t resource_cells=std::size_t(b.p.cells)*b.options.resources;
        if (host_resources.size()!=resource_cells*(b.options.independent_terrains?count:1))
            throw std::invalid_argument("Dimensão dos recursos evolutivos inválida");
        std::vector<float> expanded;
        const float* source=host_resources.data();
        if (!b.options.independent_terrains) {
            expanded.reserve(resource_cells*count);
            for (int run=0; run<count; ++run) expanded.insert(expanded.end(),host_resources.begin(),host_resources.end());
            source=expanded.data();
        }
        check(cudaMemcpy(b.resource_staging.data,source,resource_cells*count*sizeof(float),cudaMemcpyHostToDevice));
        const int tiles_x=(static_cast<int>(resource_cells)-1)/16+1;
        const auto tiles=std::size_t(tiles_x)*((count-1)/16+1);
        if (tiles>2147483647ULL) throw std::runtime_error("Recursos excedem limite de lançamento CUDA");
        transpose_birth<<<static_cast<unsigned>(tiles),dim3(16,16)>>>(b.resource_staging.data,b.resources.data,
            static_cast<int>(resource_cells),count,b.capacity,tiles_x);
        initialize_genomes<<<blocks,threads>>>(b.grids.data,b.individuals.data,b.evolution.data,b.p,b.options,first,count,b.capacity,active);
        check(cudaGetLastError());

    }
        if (b.options.database_enabled()) for (int run=0; run<count; ++run) {
            const auto index=std::uint64_t(first)+run;
            auto identity_options=b.options; identity_options.replica_offset+=index;
            genealogy.push_back(std::make_unique<Genealogy>(genealogy_files.at(run),static_cast<int>(std::sqrt(double(b.p.cells))),identity_options,
                b.options.seed+(b.options.independent_terrains?index:0),b.options.independent_terrains?0:index));
        }
    if (limited) pace(phase_begin, b.options.gpu_duty_cycle);
    if (b.options.evolution_enabled()) {
        // Population counts for SQLite come from the device only at sampled steps.
        std::vector<State> sampled_states(count);
        if (!genealogy.empty() && b.options.output) {
            check(cudaMemcpy(sampled_states.data(),b.states.data,count*sizeof(State),cudaMemcpyDeviceToHost));
            for (int run=0; run<count; ++run) genealogy[run]->sample(0,sampled_states[run].counts);
        }
        const int chunk=b.options.record_events()?16384:b.p.cells;
        std::vector<int> emitted(count);
        std::vector<LifeEvent> events(b.event_capacity);
        for (int step=1; step<=b.options.steps; ++step) {
            for (int begin=0; begin<b.p.cells;) {
                const int end=begin+std::min(chunk,b.p.cells-begin);
                advance_genomes<<<blocks,threads>>>(b.grids.data,b.states.data,b.individuals.data,b.evolution.data,
                    b.history.data,b.p,b.options,b.neighbors.data,b.offsets.data,b.resources.data,b.birth.data,
                    b.events.data,b.event_counts.data,b.event_capacity,count,b.capacity,active,step,begin,end);
                check(cudaGetLastError());
                check(cudaMemcpy(emitted.data(),b.event_counts.data,count*sizeof(int),cudaMemcpyDeviceToHost));
                for (int run=0; run<count; ++run) {
                    if (emitted[run]<0) throw std::runtime_error("Mutação CUDA sem proposta válida após 100000 tentativas");
                    if (b.options.record_events()) {
                        if (emitted[run]>b.event_capacity) throw std::runtime_error("Buffer de genealogia excedido");
                        if (emitted[run]) check(cudaMemcpy(events.data(),b.events.data+std::size_t(run)*b.event_capacity,
                            emitted[run]*sizeof(LifeEvent),cudaMemcpyDeviceToHost));
                        genealogy[run]->append(events.data(),emitted[run],std::uint64_t(step-1)*b.p.cells+end);
                    }
                }
                if (limited) pace(phase_begin,b.options.gpu_duty_cycle);
                begin=end;
            }
            if (!genealogy.empty() && b.options.output && (step%b.options.sample_every==0 || step==b.options.steps)) {
                check(cudaMemcpy(sampled_states.data(),b.states.data,count*sizeof(State),cudaMemcpyDeviceToHost));
                for (int run=0; run<count; ++run) genealogy[run]->sample(step,sampled_states[run].counts);
            }
            if (step%200==0 || step==b.options.steps)
                std::cerr << "CUDA réplicas " << first+1 << '-' << first+count << ": passo " << step << '/' << b.options.steps
                          << "; atividade média alvo " << b.options.gpu_duty_cycle*100 << "%\n";
            if (step==b.options.steps) break;
        }

    } else {
    const int chunk = (limited || b.p.cells >= 65536) ? 1 : 8;
    for (int begin = 0; begin < b.options.steps;) {
        const int end = begin + std::min(chunk, b.options.steps - begin);
        advance_batch<<<blocks, threads>>>(b.grids.data, b.states.data, b.history.data, b.p,
            b.neighbors.data, b.offsets.data, b.birth.data, b.options, count, b.capacity, active, begin, end);
        check(cudaGetLastError());
        if (limited) pace(phase_begin, b.options.gpu_duty_cycle);
        if (end % 200 == 0 || end == b.options.steps) {
            // Report completed steps, including when kernels run without pacing.
            if (!limited) check(cudaDeviceSynchronize());
            std::cerr << "CUDA réplicas " << first + 1 << '-' << first + count
                      << ": passo " << end << '/' << b.options.steps
                      << "; atividade média alvo " << b.options.gpu_duty_cycle * 100 << "%\n";
        }
        begin = end;
    }
    }
    check(cudaDeviceSynchronize());
    std::vector<Counts> result(b.history.data ? b.options.samples() * count : 0);
    if (!result.empty())
        check(cudaMemcpy2D(result.data(), std::size_t(count) * sizeof(Counts), b.history.data,
                           std::size_t(b.capacity) * sizeof(Counts), std::size_t(count) * sizeof(Counts),
                           b.options.samples(), cudaMemcpyDeviceToHost));
    if (limited) pace(phase_begin, b.options.gpu_duty_cycle);
    if (!b.options.evolution_enabled() && b.options.output)
        for (int run=0; run<static_cast<int>(genealogy.size()); ++run)
            for (std::size_t sample=0; sample<b.options.samples(); ++sample)
                genealogy[run]->sample(std::min<std::size_t>(sample*b.options.sample_every,b.options.steps),result[sample*count+run]);
    for (auto& database : genealogy) database->finish(std::uint64_t(b.options.steps)*b.p.cells);
    return result;
}
} // namespace pp
