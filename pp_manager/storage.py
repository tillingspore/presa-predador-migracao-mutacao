"""Read-only result queries, deterministic aggregation and explicit CSV export."""
from contextlib import closing, contextmanager
import csv
import hashlib
import json
from pathlib import Path
import sqlite3


def database_path(directory, run=0, runs=1):
    return Path(directory) / ('results.sqlite' if runs == 1 else f'results.run{run}.sqlite')


def resolve_database(path):
    path = Path(path).resolve()
    if path.is_dir():
        path = path / 'results.sqlite'
    if not path.is_file():
        raise ValueError('Informe results.sqlite, summary.sqlite ou a pasta de uma réplica')
    return path


@contextmanager
def read_database(path):
    path = resolve_database(path)
    with closing(sqlite3.connect(path.as_uri() + '?mode=ro', uri=True)) as db:
        db.execute('PRAGMA query_only=ON')
        yield db


def embed_metadata(path, directory):
    with closing(sqlite3.connect(path)) as db, db:
        for name in ('experiment.json', 'resources.json'):
            source = Path(directory) / name
            if source.is_file():
                db.execute('INSERT OR REPLACE INTO metadata VALUES(?,?)', (name, source.read_text()))


def scientific_hash(path):
    # Metadata may contain a relocated external terrain path. Compare scientific tables,
    # in a fixed order, rather than storage pages or path-dependent provenance.
    digest = hashlib.sha256()
    with read_database(path) as db:
        for table, order in (('run', 'id'), ('species', 'id'), ('traits', 'species_id,resource'),
                             ('individuals', 'id'), ('movements', 'individual_id,tick'),
                             ('population', 'time'), ('lineage_population', 'time,species_id'), ('diversity', 'time')):
            digest.update(table.encode())
            for row in db.execute(f'SELECT * FROM {table} ORDER BY {order}'):
                digest.update(json.dumps(row, separators=(',', ':'), allow_nan=False).encode() + b'\n')
    return digest.hexdigest()


@contextmanager
def population_rows(directory, settings):
    if settings.get('output_format') == 'sqlite':
        with read_database(database_path(directory)) as db:
            yield (dict(zip(('time', 'presa', 'predador'), row)) for row in
                   db.execute('SELECT time,presa,predador FROM population ORDER BY time'))
    else:
        with (Path(directory) / 'population.csv').open(newline='') as stream:
            rows = csv.DictReader(stream)
            if rows.fieldnames != ['time', 'presa', 'predador']:
                raise ValueError('Colunas populacionais inválidas')
            yield rows


EXPORTS = {
    'population': 'SELECT time,presa,predador FROM population ORDER BY time',
    'lineages': 'SELECT time,species_id,abundance FROM lineage_population ORDER BY time,species_id',
    'diversity': 'SELECT * FROM diversity ORDER BY time',
    'individuals': 'SELECT * FROM individual_lifetimes ORDER BY id',
    'individuals_global': 'SELECT * FROM individual_identity ORDER BY id',
    'traits': 'SELECT * FROM traits ORDER BY species_id,resource',
    'species': 'SELECT * FROM species_stats ORDER BY id',
    'movements': 'SELECT * FROM movements ORDER BY individual_id,tick',
    'summary': 'SELECT * FROM summary ORDER BY time',
}


def export_csv(source, destination, table, with_identity=False):
    # Exclusive creation: exporting never replaces source data or an existing file.
    with read_database(source) as db:
        identity = ()
        if with_identity and table != 'individuals_global':
            columns = {row[1] for row in db.execute('PRAGMA table_info(run)')}
            if not {'experiment_id','replica_id'} <= columns:
                raise ValueError('Este banco não possui identidade global de réplica (formato antigo ou resumo de lote)')
            identity = db.execute('SELECT experiment_id,replica_id FROM run').fetchone()
        cursor = db.execute(EXPORTS[table])
        with Path(destination).open('x', newline='') as stream:
            writer = csv.writer(stream)
            writer.writerow((['experiment_id','replica_id'] if identity else []) + [column[0] for column in cursor.description])
            writer.writerows((*identity,*row) for row in cursor)
    return str(Path(destination).resolve())


def analyze(source, start=0, end=2147483647, species=None, limit=20):
    with read_database(source) as db:
        db.row_factory = sqlite3.Row
        if species is not None:
            rows = db.execute('SELECT time,abundance FROM lineage_population WHERE species_id=? AND time BETWEEN ? AND ? ORDER BY time LIMIT ?',
                              (species, start, end, limit))
        else:
            rows = db.execute('SELECT p.*,d.prey_lineages,d.predator_lineages,d.prey_shannon,d.prey_simpson '
                              'FROM population p JOIN diversity d USING(time) WHERE time BETWEEN ? AND ? ORDER BY time LIMIT ?',
                              (start, end, limit))
        identity_columns = {row[1] for row in db.execute('PRAGMA table_info(run)')}
        identity = dict(db.execute('SELECT experiment_id,replica_id FROM run').fetchone()) if 'experiment_id' in identity_columns else None
        return {'database': str(resolve_database(source)), 'identity': identity, 'limit': limit,
                'rows': [dict(row) for row in rows],
                'note': 'Amostras limitadas; ausência da linhagem em um instante amostrado significa abundância zero.'}
