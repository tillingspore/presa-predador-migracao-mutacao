#pragma once
#include "simulation.h"
#include <cmath>

namespace pp {
constexpr int max_resources = 4;
struct Individual {
    std::uint64_t id = 0, lineage = 0;
    double k[max_resources]{};
};
struct EvolutionState {
    Random random;
    std::uint64_t next_id = 1, next_lineage = 3;
    int error = 0;
};
struct LifeEvent {
    std::uint64_t id = 0, parent = 0, lineage = 0, parent_lineage = 0, tick = 0, actor = 0;
    double k[max_resources]{};
    int kind = 0, cell = 0, trophic = 0, cause = 0, source_cell = 0;
};
PP_HD inline void initialize_evolution(Grid grid, Individual* individuals, std::size_t stride,
        EvolutionState& evolution, int cells, RunOptions options, std::uint64_t seed, std::uint64_t stream) {
    evolution = EvolutionState{};
    evolution.random.seed(seed ^ 0x9e3779b97f4a7c15ULL, stream);
    evolution.next_id = std::uint64_t(cells) + 1;
    for (int cell=0; cell<cells; ++cell) {
        Individual value;
        if (grid[cell]) {
            value.id = std::uint64_t(cell)+1;
            value.lineage = grid[cell];
            if (grid[cell]==1) for (int r=0; r<options.resources; ++r) value.k[r]=options.trait_total/options.resources;
        }
        individuals[std::size_t(cell)*stride]=value;
    }
}
PP_HD inline LifeEvent birth_event(const Individual& child, const Individual& parent,
                                   int cell, int trophic, std::uint64_t tick) {
    LifeEvent event;
    event.kind=1; event.id=child.id; event.parent=parent.id;
    event.lineage=child.lineage; event.parent_lineage=parent.lineage;
    event.cell=cell; event.trophic=trophic; event.tick=tick;
    for (int r=0; r<max_resources; ++r) event.k[r]=child.k[r];
    return event;
}
PP_HD inline void death_event(LifeEvent* events, int& count, const Individual& victim,
        int cell, int trophic, int cause, std::uint64_t actor, std::uint64_t tick) {
    if (!events) return;
    LifeEvent event;
    event.kind=2; event.id=victim.id; event.lineage=victim.lineage;
    event.cell=cell; event.trophic=trophic; event.cause=cause; event.actor=actor; event.tick=tick;
    events[count++]=event;
}
PP_HD inline bool mutate(Individual& child, EvolutionState& state, RunOptions options) {
    if (options.mutation_rate==0 || !state.random.chance(options.mutation_rate)) return false;
    if (options.mutation_sigma==0) return false;
    const int a=state.random.bounded(options.resources);
    const double epsilon=options.trait_total*1e-12;
    for (int attempt=0; attempt<100000; ++attempt) {
        const double u=(double(state.random.next())+0.5)*0x1p-32;
        const double v=(double(state.random.next())+0.5)*0x1p-32;
        const double normal=::sqrt(-2.0*::log(u))*::cos(6.283185307179586476925286766559*v);
        const double candidate=child.k[a]+options.mutation_sigma*normal;
        if (!(candidate>epsilon && candidate<options.trait_total-epsilon*(options.resources-1))) continue;
        const double factor=(options.trait_total-candidate)/(options.trait_total-child.k[a]);
        bool valid=true;
        for (int r=0; r<options.resources; ++r) if (r!=a && !(child.k[r]*factor>epsilon)) valid=false;
        if (!valid) continue;
        if (candidate==child.k[a]) return false;
        for (int r=0; r<options.resources; ++r) child.k[r]=r==a ? candidate : child.k[r]*factor;
        child.lineage=state.next_lineage++;
        return true;
    }
    state.error=1; // Never silently clamp or drop a requested mutation.
    return false;
}
// Same asynchronous birth/death/predation rules; mutation has its own RNG stream.
// Resources are [resource][cell], with stride between cells for CUDA batches.
// At most two lifecycle records per event (prey killed + predator offspring).
PP_HD inline void evolution_events(Grid grid, State& state, Individual* individuals,
        std::size_t stride, EvolutionState& evolution, Parameters p, RunOptions options,
        const int* neighbors, const int* offsets, const float* resources, const float* legacy_birth,
        int step, int begin, int end, LifeEvent* events, int& event_count, std::size_t birth_stride=1) {
    if (state.counts.prey==0 && state.counts.predators==0) return;
    for (int event=begin; event<end && !evolution.error; ++event) {
        const int cell=state.random.bounded(p.cells);
        const int trophic=grid[cell];
        if (!trophic) continue;
        auto& parent=individuals[std::size_t(cell)*stride];
        const auto tick=std::uint64_t(step-1)*p.cells+event+1;
        if (state.random.chance(trophic==1 ? p.prey_death : p.predator_death)) {
            death_event(events,event_count,parent,cell,trophic,1,0,tick);
            set(grid,state.counts,cell,0);
            parent=Individual{};
            continue;
        }
        const auto start=offsets ? std::size_t(offsets[cell]) : std::size_t(cell)*4;
        const int degree=offsets ? offsets[cell+1]-offsets[cell] : 4;
        const float mobility=trophic==1?options.prey_move:options.predator_move;
        if (mobility>0 && state.random.chance(mobility)) {
            int count=0;
            for (int j=0; j<degree; ++j) count+=grid[neighbors[start+j]]==0;
            if (count) {
                int chosen=state.random.bounded(count), target=-1;
                for (int j=0; j<degree; ++j) {
                    const int candidate=neighbors[start+j];
                    if (grid[candidate]==0 && chosen--==0) { target=candidate; break; }
                }
                if (events) {
                    LifeEvent movement;
                    movement.kind=3; movement.id=parent.id; movement.lineage=parent.lineage;
                    movement.cell=target; movement.source_cell=cell; movement.trophic=trophic; movement.tick=tick;
                    events[event_count++]=movement;
                }
                individuals[std::size_t(target)*stride]=parent;
                parent=Individual{};
                set(grid,state.counts,cell,0); set(grid,state.counts,target,trophic);
            }
            continue; // A movement attempt replaces reproduction/predation in this event.
        }
        if (trophic==1) {
            int count=0;
            for (int j=0; j<degree; ++j) count += grid[neighbors[start+j]]==0;
            if (!count) continue;
            int chosen=state.random.bounded(count), target=-1;
            for (int j=0; j<degree; ++j) {
                int candidate=neighbors[start+j];
                if (grid[candidate]==0 && chosen--==0) { target=candidate; break; }
            }
            float probability=1;
            if (options.resources==1) probability=legacy_birth[std::size_t(target)*birth_stride];
            else for (int r=0; r<options.resources; ++r) {
                const double resource=resources[(std::size_t(r)*p.cells+target)*stride];
                const float value=static_cast<float>(resource/(resource+parent.k[r]));
                if (value<probability) probability=value;
            }
            if (!state.random.chance(probability)) continue;
            Individual child=parent;
            child.id=evolution.next_id++;
            mutate(child,evolution,options);
            if (evolution.error) return;
            set(grid,state.counts,target,1);
            individuals[std::size_t(target)*stride]=child;
            if (events) events[event_count++]=birth_event(child,parent,target,1,tick);
        } else if (degree) {
            const int target=neighbors[start+state.random.bounded(degree)];
            if (grid[target]!=1) continue;
            auto& victim=individuals[std::size_t(target)*stride];
            const bool reproduce=state.random.chance(p.predator_birth);
            death_event(events,event_count,victim,target,1,2,parent.id,tick);
            if (reproduce) {
                Individual child=parent;
                child.id=evolution.next_id++;
                set(grid,state.counts,target,2);
                victim=child;
                if (events) events[event_count++]=birth_event(child,parent,target,2,tick);
            } else { set(grid,state.counts,target,0); victim=Individual{}; }
        }
    }
}
} // namespace pp
