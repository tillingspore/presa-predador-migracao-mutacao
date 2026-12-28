"""SQLite output parity, indexed lineage analysis, optional history and replay."""
from contextlib import closing
import csv
import json
import math
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import uuid
import shutil
import unittest

ROOT = Path(__file__).resolve().parents[1]


class SQLiteResultsTests(unittest.TestCase):
    def command(self, *args, ok=True):
        process = subprocess.run([sys.executable, str(ROOT/'ger_linux.py'), *map(str,args)],
                                 cwd=ROOT, capture_output=True, text=True)
        self.assertEqual(process.returncode == 0, ok, process.stdout+process.stderr)
        return process

    def run_at(self, path, *extra, external=None):
        terrain = ['--terrain', external] if external else ['--hurst', '.5', '--terrain-seed', '123']
        return self.command('run', '--executable', ROOT/'bin/pp', '--size', 12,
            '--prey-death', '.02', '--predator-death', '.1', '--predator-birth', '.2', '--k', '.2',
            '--seed', '456', '--runs', 2, '--steps', 37, '--sample-every', 7,
            '--threads', 2, '--batch-size', 2, '--output-dir', path, *terrain, *extra)

    def rows(self, path, sql):
        with closing(sqlite3.connect(path)) as db:
            return db.execute(sql).fetchall()

    def test_default_sqlite_matches_csv_and_exports_without_overwrite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            self.run_at(root/'sql')
            self.run_at(root/'csv', '--output-format', 'csv')
            self.assertFalse(list((root/'sql').glob('*.csv')))
            for run in range(2):
                database=root/'sql'/f'results.run{run}.sqlite'
                self.assertEqual(self.rows(database, 'PRAGMA integrity_check'), [('ok',)])
                self.assertEqual(self.rows(database, 'PRAGMA foreign_key_check'), [])
                self.assertEqual(self.rows(database, 'SELECT COUNT(*) FROM individuals'), [(0,)])
                self.assertEqual(self.rows(database, 'SELECT time FROM population'), [(t,) for t in (0,7,14,21,28,35,37)])
                manifest=json.loads(self.rows(database, "SELECT json FROM metadata WHERE name='experiment.json'")[0][0])
                self.assertEqual(manifest['simulation']['output_format'], 'sqlite')
                exported=root/f'export{run}.csv'
                self.command('export',database,'--output',exported)
                with exported.open() as a, (root/'csv'/f'population.csv.run{run}.csv').open() as b:
                    self.assertEqual(list(csv.reader(a)),list(csv.reader(b)))
                self.command('export', database, '--output', exported, ok=False)
            self.command('replay',root/'sql','--output-dir',root/'replay')
            self.assertEqual((root/'sql'/'replicates.jsonl').read_bytes(), (root/'replay'/'replicates.jsonl').read_bytes())

    def test_lineage_samples_counters_metrics_and_ensemble_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=('--resources',3,'--mutation-rate',.7,'--prey-move',.1,'--terrain-per-run')
            self.run_at(root/'tracked', *args, '--track-individuals')
            self.run_at(root/'light', *args)
            for index in range(2):
                directory=root/'tracked'/f'run-{index:06d}'
                database=directory/'results.sqlite'
                other=root/'light'/directory.name/'results.sqlite'
                self.assertFalse(list(directory.glob('*.csv')))
                for table, order in [('population','time'),('lineage_population','time,species_id'),('diversity','time'),('traits','species_id,resource'),('species','id')]:
                    self.assertEqual(self.rows(database,f'SELECT * FROM {table} ORDER BY {order}'),self.rows(other,f'SELECT * FROM {table} ORDER BY {order}'))
                with closing(sqlite3.connect(database)) as db:
                    self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(),[])
                    for time,prey,predator in db.execute('SELECT * FROM population'):
                        tick=time*144
                        expected=db.execute('SELECT species_id,COUNT(*) FROM individuals WHERE birth_tick<=? AND (death_tick IS NULL OR death_tick>?) GROUP BY species_id ORDER BY species_id',(tick,tick)).fetchall()
                        self.assertEqual(expected,db.execute('SELECT species_id,abundance FROM lineage_population WHERE time=? ORDER BY species_id',(time,)).fetchall())
                        self.assertEqual(sum(n for species,n in expected),prey+predator)
                        prey_abundances=[n for species,n in expected if db.execute('SELECT trophic FROM species WHERE id=?',(species,)).fetchone()[0]==1]
                        fractions=[n/prey for n in prey_abundances] if prey else []
                        richness,predator_richness,shannon,simpson=db.execute('SELECT prey_lineages,predator_lineages,prey_shannon,prey_simpson FROM diversity WHERE time=?',(time,)).fetchone()
                        self.assertEqual(richness,len(prey_abundances))
                        self.assertEqual(predator_richness,int(predator>0))
                        self.assertAlmostEqual(shannon,-sum(p*math.log(p) for p in fractions))
                        self.assertAlmostEqual(simpson,1-sum(p*p for p in fractions) if prey else 0)
                    expected=db.execute('SELECT species_id,COUNT(*),SUM(death_tick IS NOT NULL) FROM individuals GROUP BY species_id ORDER BY species_id').fetchall()
                    self.assertEqual(expected,db.execute('SELECT id,total_born,total_dead FROM species_stats ORDER BY id').fetchall())
                    plan=db.execute('EXPLAIN QUERY PLAN SELECT time,abundance FROM lineage_population WHERE species_id=3 AND time BETWEEN 0 AND 37 ORDER BY time').fetchall()
                    self.assertTrue(any('lineage_time' in str(row) for row in plan), plan)
                    self.assertTrue(db.execute('SELECT MAX(prey_lineages) FROM diversity').fetchone()[0]>1)
                result=self.command('analyze',directory,'--species',3,'--limit',2)
                self.assertLessEqual(len(json.loads(result.stdout)['rows']),2)
                self.assertEqual(self.rows(other,'SELECT COUNT(*) FROM individuals'),[(0,)])
            self.assertTrue((root/'tracked'/'summary.sqlite').exists())
            self.assertFalse((root/'tracked'/'summary.csv').exists())
            self.command('export',root/'tracked'/'summary.sqlite','--table','summary','--output',root/'summary.csv')
            self.command('replay',root/'tracked','--output-dir',root/'replay')
            self.assertEqual((root/'tracked'/'summary.sqlite').read_bytes(),(root/'replay'/'summary.sqlite').read_bytes())

    def test_global_identity_isolation_replay_and_parent_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=('--track-individuals','--resources',2,'--mutation-rate',.5)
            self.run_at(root/'first',*args)
            self.run_at(root/'second',*args)
            identities=[]
            with closing(sqlite3.connect(':memory:')) as merged:
                merged.execute('PRAGMA foreign_keys=ON')
                merged.execute('CREATE TABLE individuals(experiment_id TEXT,replica_id INTEGER,id INTEGER,parent_id INTEGER,PRIMARY KEY(experiment_id,replica_id,id),FOREIGN KEY(experiment_id,replica_id,parent_id) REFERENCES individuals(experiment_id,replica_id,id))')
                for experiment in ('first','second'):
                    experiment_ids=set()
                    for replica in range(2):
                        database=root/experiment/f'results.run{replica}.sqlite'
                        with closing(sqlite3.connect(database)) as db:
                            identifier,index=db.execute('SELECT experiment_id,replica_id FROM run').fetchone()
                            self.assertEqual(uuid.UUID(identifier).version,4)
                            self.assertEqual(index,replica)
                            experiment_ids.add(identifier)
                            rows=db.execute('SELECT experiment_id,replica_id,id,parent_id FROM individual_identity ORDER BY id').fetchall()
                            merged.executemany('INSERT INTO individuals VALUES(?,?,?,?)',rows)
                            self.assertEqual(db.execute('SELECT COUNT(*) FROM individual_identity c JOIN individual_identity p ON c.parent_id=p.id WHERE c.parent_key!=p.individual_key').fetchone()[0],0)
                            self.assertGreater(db.execute('SELECT COUNT(*) FROM individual_identity WHERE parent_key IS NOT NULL').fetchone()[0],0)
                    self.assertEqual(len(experiment_ids),1)
                    identities.append(experiment_ids.pop())
                self.assertNotEqual(*identities)
                self.assertEqual(merged.execute('PRAGMA foreign_key_check').fetchall(),[])
            self.command('replay',root/'first','--output-dir',root/'replayed')
            self.assertEqual((root/'first'/'replicates.jsonl').read_bytes(),(root/'replayed'/'replicates.jsonl').read_bytes())
            copied=root/'relocated.sqlite'
            shutil.copyfile(root/'first'/'results.run1.sqlite',copied)
            result=json.loads(self.command('analyze',copied,'--limit',1).stdout)
            self.assertEqual(result['identity'],{'experiment_id':identities[0],'replica_id':1})
            self.command('export',copied,'--table','individuals','--with-identity','--output',root/'scoped.csv')
            with (root/'scoped.csv').open() as stream:
                rows=list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertTrue(all(r['experiment_id']==identities[0] and r['replica_id']=='1' for r in rows))
            self.run_at(root/'batch',*args,'--terrain-per-run','--runs',5,'--batch-size',2)
            identifier=json.loads((root/'batch'/'ensemble.json').read_text())['simulation']['experiment_id']
            for replica in range(5):
                self.assertEqual(self.rows(root/'batch'/f'run-{replica:06d}'/'results.sqlite','SELECT experiment_id,replica_id FROM run'),[(identifier,replica)])
            self.assertEqual(self.rows(root/'batch'/'summary.sqlite','SELECT experiment_id,replica_offset,replicas FROM experiment_identity'),[(identifier,0,5)])
            self.command('replay',root/'batch'/'run-000003','--output-dir',root/'single-replay')
            self.assertEqual(self.rows(root/'single-replay'/'results.sqlite','SELECT experiment_id,replica_id FROM run'),[(identifier,3)])

    def test_external_relocation_no_output_and_zero_steps(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            terrain=root/'terrain.dat'; terrain.write_text('0.5\n'*144)
            self.run_at(root/'external','--k',0,external=terrain)
            moved=root/'moved.dat'; terrain.rename(moved)
            self.command('replay',root/'external','--terrain',moved,'--output-dir',root/'replayed')
            self.run_at(root/'empty','--no-output','--track-individuals','--resources',2,'--mutation-rate',.1)
            db=root/'empty'/'results.run0.sqlite'
            self.assertEqual(self.rows(db,'SELECT COUNT(*) FROM population'),[(0,)])
            self.assertTrue(self.rows(db,'SELECT COUNT(*) FROM individuals')[0][0]>0)
            self.command('replay',root/'empty','--output-dir',root/'empty-replayed')
            self.run_at(root/'zero','--steps',0)
            self.assertEqual(self.rows(root/'zero'/'results.run0.sqlite','SELECT COUNT(*) FROM population'),[(1,)])


if __name__=='__main__':
    unittest.main()
