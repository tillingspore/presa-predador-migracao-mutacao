#include "genealogy.h"
#include <sqlite3.h>
#include <stdexcept>
#include <string>
#include <vector>
#include <map>
#include <cmath>
#include <fstream>
#include <sstream>

namespace pp {
namespace {
void check(int code, sqlite3* db) {
    if (code!=SQLITE_OK && code!=SQLITE_DONE && code!=SQLITE_ROW)
        throw std::runtime_error(std::string("SQLite: ")+(db ? sqlite3_errmsg(db) : "falha ao abrir"));
}
}
struct Genealogy::Impl {
    sqlite3* db=nullptr;
    sqlite3_stmt *species=nullptr, *trait=nullptr, *birth=nullptr, *death=nullptr, *observed=nullptr, *movement=nullptr, *position=nullptr;
    int resources;
    RunOptions options;
    std::map<std::uint64_t,std::uint64_t> alive;
    sqlite3_stmt *population=nullptr, *abundance=nullptr, *metric=nullptr, *counter=nullptr;

    ~Impl() {
        for (auto* statement : {species,trait,birth,death,observed,movement,position,population,abundance,metric,counter}) sqlite3_finalize(statement);
        if (db) sqlite3_close(db);
    }
    void exec(const std::string& sql) { check(sqlite3_exec(db,sql.c_str(),nullptr,nullptr,nullptr),db); }
    void prepare(sqlite3_stmt*& statement, const char* sql) { check(sqlite3_prepare_v2(db,sql,-1,&statement,nullptr),db); }
    void number(sqlite3_stmt* statement,int column,std::uint64_t value) { check(sqlite3_bind_int64(statement,column,static_cast<sqlite3_int64>(value)),db); }
    void nullable(sqlite3_stmt* statement,int column,std::uint64_t value) {
        if (value) number(statement,column,value); else check(sqlite3_bind_null(statement,column),db);
    }
    void step(sqlite3_stmt* statement) {
        check(sqlite3_step(statement),db); check(sqlite3_reset(statement),db); check(sqlite3_clear_bindings(statement),db);
    }
    void record(const LifeEvent& event) {
        if (event.kind==1) {
            number(species,1,event.lineage); number(species,2,event.trophic);
            nullable(species,3,event.parent_lineage); number(species,4,event.tick);
            step(species);
            const bool created=sqlite3_changes(db)!=0;
            if (created && event.trophic==1) for (int r=0; r<resources; ++r) {
                number(trait,1,event.lineage); number(trait,2,r);
                check(sqlite3_bind_double(trait,3,event.k[r]),db); step(trait);
            }
            ++alive[event.lineage];
            number(counter,1,1); number(counter,2,0); number(counter,3,event.tick); number(counter,4,event.lineage); step(counter);
            if (!options.track_individuals) return;
            number(birth,1,event.id); nullable(birth,2,event.parent); number(birth,3,event.lineage);
            number(birth,4,event.trophic); number(birth,5,event.cell); number(birth,6,event.tick);
            step(birth);
        } else if (event.kind==2) {
            auto it=alive.find(event.lineage);
            if (it==alive.end() || it->second==0) throw std::runtime_error("Contador de linhagem inválido");
            if (--it->second==0) alive.erase(it);
            number(counter,1,0); number(counter,2,1); number(counter,3,event.tick); number(counter,4,event.lineage); step(counter);
            if (!options.track_individuals) return;
            number(death,1,event.tick); number(death,2,event.cause); nullable(death,3,event.actor);
            number(death,4,event.id); step(death);
            if (sqlite3_changes(db)!=1) throw std::runtime_error("Genealogia: morte sem indivíduo vivo correspondente");
        } else if (event.kind==3) {
            if (!options.track_individuals) return;
            number(movement,1,event.id); number(movement,2,event.tick);
            number(movement,3,event.source_cell); number(movement,4,event.cell); step(movement);
            number(position,1,event.cell); number(position,2,event.id); number(position,3,event.source_cell); step(position);
            if (sqlite3_changes(db)!=1) throw std::runtime_error("Genealogia: deslocamento incompatível com o estado atual");
        } else throw std::runtime_error("Genealogia: tipo de evento inválido");
    }
};
std::filesystem::path genealogy_path(const std::filesystem::path& directory,int run,int runs,bool results) {
    const std::string stem=results?"results":"individuals";
    return directory/(runs==1 ? stem+".sqlite" : stem+".run"+std::to_string(run)+".sqlite");
}
Genealogy::Genealogy(const std::filesystem::path& path,int side,RunOptions options,std::uint64_t seed,std::uint64_t stream)
    : impl_(std::make_unique<Impl>()) {
    auto& b=*impl_; b.resources=options.resources; b.options=options;
    if (std::filesystem::exists(path)) throw std::runtime_error("Banco de indivíduos já existe: "+path.string());
    check(sqlite3_open_v2(path.string().c_str(),&b.db,SQLITE_OPEN_READWRITE|SQLITE_OPEN_CREATE,nullptr),b.db);
    sqlite3_busy_timeout(b.db,5000);
    b.exec("PRAGMA foreign_keys=ON; PRAGMA journal_mode=DELETE; PRAGMA synchronous=NORMAL;");
    b.exec(R"SQL(
CREATE TABLE run(id INTEGER PRIMARY KEY CHECK(id=1), schema_version INTEGER NOT NULL,
 experiment_id TEXT NOT NULL, replica_id INTEGER NOT NULL CHECK(replica_id>=0),
 side INTEGER NOT NULL, resources INTEGER NOT NULL, population_seed TEXT NOT NULL,
 rng_stream TEXT NOT NULL, mutation_rate REAL NOT NULL, mutation_sigma REAL NOT NULL,
 trait_total REAL NOT NULL, prey_move REAL NOT NULL, predator_move REAL NOT NULL, observed_tick INTEGER NOT NULL DEFAULT 0,
 status TEXT NOT NULL DEFAULT 'running', track_individuals INTEGER NOT NULL DEFAULT 0, event_counts INTEGER NOT NULL DEFAULT 0, sample_every INTEGER NOT NULL DEFAULT 1, requested_steps INTEGER NOT NULL DEFAULT 0);
CREATE UNIQUE INDEX run_identity ON run(experiment_id,replica_id);
CREATE TABLE species(id INTEGER PRIMARY KEY, trophic INTEGER NOT NULL CHECK(trophic IN (1,2)),
 parent_species_id INTEGER REFERENCES species(id), origin_tick INTEGER NOT NULL,
 total_born INTEGER NOT NULL DEFAULT 0, total_dead INTEGER NOT NULL DEFAULT 0, last_death INTEGER);
CREATE TABLE traits(species_id INTEGER REFERENCES species(id), resource INTEGER NOT NULL,
 k REAL NOT NULL CHECK(k>=0), PRIMARY KEY(species_id,resource));
CREATE TABLE individuals(id INTEGER PRIMARY KEY, parent_id INTEGER REFERENCES individuals(id),
 species_id INTEGER NOT NULL REFERENCES species(id), trophic INTEGER NOT NULL CHECK(trophic IN (1,2)),
 cell INTEGER NOT NULL, birth_cell INTEGER NOT NULL, birth_tick INTEGER NOT NULL, death_tick INTEGER,
 death_cause INTEGER CHECK(death_cause IN (1,2)), killer_id INTEGER REFERENCES individuals(id),
 CHECK(death_tick IS NULL OR death_tick>=birth_tick));
CREATE TABLE movements(individual_id INTEGER NOT NULL REFERENCES individuals(id),
 tick INTEGER NOT NULL, from_cell INTEGER NOT NULL, to_cell INTEGER NOT NULL,
 PRIMARY KEY(individual_id,tick));
CREATE INDEX individuals_parent ON individuals(parent_id);
CREATE INDEX individuals_species ON individuals(species_id);
CREATE VIEW individual_identity AS SELECT r.experiment_id,r.replica_id,i.*,
 r.experiment_id||':'||r.replica_id||':'||i.id AS individual_key,
 CASE WHEN i.parent_id IS NOT NULL THEN r.experiment_id||':'||r.replica_id||':'||i.parent_id END AS parent_key,
 r.experiment_id||':'||r.replica_id||':'||i.species_id AS species_key,
 CASE WHEN i.killer_id IS NOT NULL THEN r.experiment_id||':'||r.replica_id||':'||i.killer_id END AS killer_key
 FROM individuals i CROSS JOIN run r;
CREATE VIEW individual_lifetimes AS SELECT i.*, cell%r.side AS x, cell/r.side AS y,
 birth_tick*1.0/(r.side*r.side) AS birth_time,
 death_tick*1.0/(r.side*r.side) AS death_time,
 (COALESCE(death_tick,r.observed_tick)-birth_tick)*1.0/(r.side*r.side) AS observed_lifetime,
 death_tick IS NULL AS right_censored FROM individuals i CROSS JOIN run r;
CREATE VIEW species_stats AS SELECT s.id,s.trophic,s.parent_species_id,s.origin_tick,
 CASE WHEN r.event_counts THEN s.total_born END AS total_born,
 CASE WHEN r.event_counts THEN s.total_dead END AS total_dead,
 CASE WHEN r.event_counts THEN s.total_born-s.total_dead
 WHEN EXISTS(SELECT 1 FROM population) THEN COALESCE((SELECT abundance FROM lineage_population
 WHERE species_id=s.id AND time=(SELECT MAX(time) FROM population)),0) END AS alive,
 s.origin_tick AS first_birth_tick,
 CASE WHEN r.event_counts AND s.total_born=s.total_dead THEN s.last_death END AS extinction_tick,
 CASE WHEN r.event_counts THEN
 (CASE WHEN s.total_born=s.total_dead THEN s.last_death ELSE r.observed_tick END-s.origin_tick)*1.0/(r.side*r.side)
 END AS observed_persistence FROM species s CROSS JOIN run r;
CREATE TABLE metadata(name TEXT PRIMARY KEY, json TEXT NOT NULL) WITHOUT ROWID;
CREATE TABLE population(time INTEGER PRIMARY KEY, presa INTEGER NOT NULL CHECK(presa>=0), predador INTEGER NOT NULL CHECK(predador>=0));
CREATE TABLE lineage_population(time INTEGER NOT NULL REFERENCES population(time), species_id INTEGER NOT NULL REFERENCES species(id),
 abundance INTEGER NOT NULL CHECK(abundance>0), PRIMARY KEY(time,species_id)) WITHOUT ROWID;
CREATE INDEX lineage_time ON lineage_population(species_id,time,abundance);
CREATE TABLE diversity(time INTEGER PRIMARY KEY REFERENCES population(time), prey_lineages INTEGER NOT NULL,
 predator_lineages INTEGER NOT NULL, prey_shannon REAL NOT NULL, prey_simpson REAL NOT NULL);
CREATE INDEX individuals_birth ON individuals(birth_tick);
CREATE INDEX individuals_death ON individuals(death_tick) WHERE death_tick IS NOT NULL;
)SQL");
    sqlite3_stmt* meta=nullptr;
    b.prepare(meta,"INSERT INTO run(id,schema_version,side,resources,population_seed,rng_stream,mutation_rate,mutation_sigma,trait_total,prey_move,predator_move,experiment_id,replica_id) VALUES(1,3,?,?,?,?,?,?,?,?,?,?,?)");
    b.number(meta,1,side); b.number(meta,2,options.resources);
    const auto seed_text=std::to_string(seed), stream_text=std::to_string(stream);
    check(sqlite3_bind_text(meta,3,seed_text.c_str(),-1,SQLITE_TRANSIENT),b.db);
    check(sqlite3_bind_text(meta,4,stream_text.c_str(),-1,SQLITE_TRANSIENT),b.db);
    check(sqlite3_bind_double(meta,5,options.mutation_rate),b.db);
    check(sqlite3_bind_double(meta,6,options.mutation_sigma),b.db);
    check(sqlite3_bind_double(meta,7,options.trait_total),b.db);
    check(sqlite3_bind_double(meta,8,options.prey_move),b.db);
    check(sqlite3_bind_double(meta,9,options.predator_move),b.db);
    check(sqlite3_bind_text(meta,10,options.experiment_id,-1,SQLITE_TRANSIENT),b.db);
    b.number(meta,11,options.replica_offset);
    check(sqlite3_step(meta),b.db); sqlite3_finalize(meta);
    b.exec("UPDATE run SET track_individuals="+std::to_string(options.track_individuals)+",event_counts="+std::to_string(options.record_events())+",sample_every="+std::to_string(options.sample_every)+",requested_steps="+std::to_string(options.steps));
    b.prepare(b.species,"INSERT OR IGNORE INTO species(id,trophic,parent_species_id,origin_tick) VALUES(?,?,?,?)");
    b.prepare(b.counter,"UPDATE species SET total_born=total_born+?1,total_dead=total_dead+?2,last_death=CASE WHEN ?2 THEN ?3 ELSE last_death END WHERE id=?4");
    b.prepare(b.population,"INSERT INTO population VALUES(?,?,?)");
    b.prepare(b.abundance,"INSERT INTO lineage_population VALUES(?,?,?)");
    b.prepare(b.metric,"INSERT INTO diversity VALUES(?,?,?,?,?)");
    b.prepare(b.trait,"INSERT INTO traits VALUES(?,?,?)");
    b.prepare(b.birth,"INSERT INTO individuals(id,parent_id,species_id,trophic,cell,birth_cell,birth_tick) VALUES(?1,?2,?3,?4,?5,?5,?6)");
    b.prepare(b.death,"UPDATE individuals SET death_tick=?,death_cause=?,killer_id=? WHERE id=? AND death_tick IS NULL");
    b.prepare(b.movement,"INSERT INTO movements VALUES(?,?,?,?)");
    b.prepare(b.position,"UPDATE individuals SET cell=? WHERE id=? AND cell=? AND death_tick IS NULL");
    b.prepare(b.observed,"UPDATE run SET observed_tick=? WHERE id=1");
    // Recreate only the initial random draws; does not advance the live simulation RNG.
    const int cells=side*side;
    std::vector<std::uint8_t> grid(cells);
    State state;
    initialize({grid.data(),1},state,cells,seed,stream);
    b.exec("BEGIN");
    if (options.track_individuals) {
        std::vector<Individual> individuals(cells);
        EvolutionState evolution;
        initialize_evolution({grid.data(),1},individuals.data(),1,evolution,cells,options,seed,stream);
        for (int cell=0; cell<cells; ++cell) if (grid[cell]) b.record(birth_event(individuals[cell],Individual{},cell,grid[cell],0));
    } else {
        // Aggregate founders in two inserts when individual IDs are not requested.
        for (int trophic=1; trophic<=2; ++trophic) {
            const int count=trophic==1?state.counts.prey:state.counts.predators;
            if (!count) continue;
            Individual founder; founder.lineage=trophic;
            if (trophic==1) for (int r=0;r<options.resources;++r) founder.k[r]=options.trait_total/options.resources;
            b.record(birth_event(founder,Individual{},0,trophic,0));
            b.number(b.counter,1,count-1); b.number(b.counter,2,0); b.number(b.counter,3,0); b.number(b.counter,4,trophic); b.step(b.counter);
            b.alive[trophic]=count;
        }
    }
    b.exec("COMMIT");
}
Genealogy::~Genealogy()=default;
void Genealogy::append(const LifeEvent* events,int count,std::uint64_t observed_tick) {
    auto& b=*impl_; b.exec("BEGIN");
    try {
        for (int i=0; i<count; ++i) b.record(events[i]);
        b.number(b.observed,1,observed_tick); b.step(b.observed); b.exec("COMMIT");
    } catch (...) { sqlite3_exec(b.db,"ROLLBACK",nullptr,nullptr,nullptr); throw; }
}
void Genealogy::sample(int time,Counts counts) {
    auto& b=*impl_;
    if (!b.options.sqlite_output || !b.options.output) return;
    if (!b.options.record_events()) {
        b.alive.clear();
        if (counts.prey) b.alive[1]=counts.prey;
        if (counts.predators) b.alive[2]=counts.predators;
    }
    std::uint64_t prey=0,predators=0,richness=0;
    double shannon=0,concentration=0;
    for (const auto& entry:b.alive) {
        if (entry.first==2) predators+=entry.second;
        else {
            prey+=entry.second; ++richness;
            const double fraction=counts.prey?double(entry.second)/counts.prey:0;
            if (fraction>0) { shannon-=fraction*std::log(fraction); concentration+=fraction*fraction; }
        }
    }
    if (prey!=std::uint64_t(counts.prey) || predators!=std::uint64_t(counts.predators))
        throw std::runtime_error("Abundâncias por linhagem diferem da população");
    b.exec("BEGIN");
    try {
        b.number(b.population,1,time); b.number(b.population,2,counts.prey); b.number(b.population,3,counts.predators); b.step(b.population);
        for (const auto& entry:b.alive) {
            b.number(b.abundance,1,time); b.number(b.abundance,2,entry.first); b.number(b.abundance,3,entry.second); b.step(b.abundance);
        }
        b.number(b.metric,1,time); b.number(b.metric,2,richness); b.number(b.metric,3,predators?1:0);
        check(sqlite3_bind_double(b.metric,4,shannon),b.db);
        check(sqlite3_bind_double(b.metric,5,prey?1-concentration:0),b.db); b.step(b.metric);
        b.exec("COMMIT");
    } catch (...) { sqlite3_exec(b.db,"ROLLBACK",nullptr,nullptr,nullptr); throw; }
}
void Genealogy::finish(std::uint64_t tick) {
    auto& b=*impl_;
    b.number(b.observed,1,tick); b.step(b.observed);
    b.exec("UPDATE run SET status='complete' WHERE id=1");
}
void embed_metadata(const std::filesystem::path& database,const std::filesystem::path& directory) {
    sqlite3* db=nullptr;
    check(sqlite3_open_v2(database.string().c_str(),&db,SQLITE_OPEN_READWRITE,nullptr),db);
    sqlite3_stmt* statement=nullptr;
    try {
        check(sqlite3_prepare_v2(db,"INSERT OR REPLACE INTO metadata VALUES(?,?)",-1,&statement,nullptr),db);
        check(sqlite3_exec(db,"BEGIN",nullptr,nullptr,nullptr),db);
        for (const auto* name:{"experiment.json","resources.json"}) {
            std::ifstream input(directory/name);
            if (!input) continue;
            std::ostringstream content; content<<input.rdbuf(); const auto value=content.str();
            check(sqlite3_bind_text(statement,1,name,-1,SQLITE_STATIC),db);
            check(sqlite3_bind_text(statement,2,value.c_str(),-1,SQLITE_TRANSIENT),db);
            check(sqlite3_step(statement),db); check(sqlite3_reset(statement),db);
        }
        check(sqlite3_exec(db,"COMMIT",nullptr,nullptr,nullptr),db);
    } catch (...) { sqlite3_finalize(statement); sqlite3_close(db); throw; }
    sqlite3_finalize(statement); sqlite3_close(db);
}
} // namespace pp
