"""Genealogy invariants, movement conservation, mutations and exact replay."""
import csv
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess
import sys
import tempfile
import unittest

ROOT=Path(__file__).resolve().parents[1]

class EvolutionTests(unittest.TestCase):
    def launch(self,destination,*extra):
        args=[sys.executable,str(ROOT/'ger_linux.py'),'run','--output-format','csv','--executable',str(ROOT/'bin/pp'),
              '--size','12','--prey-death','0.02','--predator-death','0.1','--predator-birth','0.2',
              '--k','0.2','--hurst','0.5','--terrain-seed','123','--seed','456','--runs','2',
              '--steps','80','--threads','2','--batch-size','2','--output-dir',str(destination),*map(str,extra)]
        if '--terrain' in extra:
            for option in ('--hurst','--terrain-seed'):
                index=args.index(option)
                del args[index:index+2]
        p=subprocess.run(args,capture_output=True,text=True,cwd=ROOT)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)
        return p

    def replay(self,source,destination):
        p=subprocess.run([sys.executable,str(ROOT/'ger_linux.py'),'replay',str(source),'--output-dir',str(destination)],capture_output=True,text=True,cwd=ROOT)
        self.assertEqual(p.returncode,0,p.stdout+p.stderr)

    def validate_database(self,path,population):
        with closing(sqlite3.connect(path)) as db:
            self.assertEqual(db.execute('PRAGMA integrity_check').fetchone()[0],'ok')
            self.assertEqual(db.execute('PRAGMA foreign_key_check').fetchall(),[])
            self.assertEqual(db.execute('SELECT status FROM run').fetchone()[0],'complete')
            rows=db.execute('SELECT id,parent_id,birth_tick,death_tick,trophic FROM individuals').fetchall()
            by_id={row[0]:row for row in rows}
            for identifier,parent,birth,death,trophic in rows:
                if parent is not None:
                    p=by_id[parent]
                    self.assertLess(p[2],birth)
                    self.assertTrue(p[3] is None or p[3]>=birth)
                    self.assertEqual(p[4],trophic)
                self.assertTrue(death is None or death>=birth)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM individuals WHERE death_cause=2 AND (trophic!=1 OR killer_id IS NULL)').fetchone()[0],0)
            self.assertEqual(db.execute('SELECT COUNT(*) FROM (SELECT cell FROM individuals WHERE death_tick IS NULL GROUP BY cell HAVING COUNT(*)>1)').fetchone()[0],0)
            if population:
                with population.open() as f: samples=list(csv.DictReader(f))
                for sample in samples:
                    tick=int(sample['time'])*144
                    alive=dict(db.execute('SELECT trophic,COUNT(*) FROM individuals WHERE birth_tick<=? AND (death_tick IS NULL OR death_tick>?) GROUP BY trophic',(tick,tick)))
                    self.assertEqual(alive.get(1,0),int(sample['presa']))
                    self.assertEqual(alive.get(2,0),int(sample['predador']))
            total=db.execute('SELECT trait_total FROM run').fetchone()[0]
            for ksum,kmin in db.execute('SELECT SUM(k),MIN(k) FROM traits GROUP BY species_id'):
                self.assertAlmostEqual(ksum,total,places=12)
                self.assertGreater(kmin,0)

    def test_external_terrain_tracking_and_movement_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            terrain=root/'terrain.dat'
            terrain.write_text('0.5\n'*144)
            self.launch(root/'tracked','--terrain',terrain,'--track-individuals',
                        '--prey-move','0.1','--predator-move','0.2')
            for run in range(2):
                self.validate_database(root/'tracked'/f'individuals.run{run}.sqlite',
                                       root/'tracked'/f'population.csv.run{run}.csv')
            self.replay(root/'tracked',root/'replay')

    def test_tracking_preserves_original_and_replays(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            self.launch(root/'plain')
            self.launch(root/'tracked','--track-individuals')
            for run in range(2):
                name=f'population.csv.run{run}.csv'
                self.assertEqual((root/'plain'/name).read_bytes(),(root/'tracked'/name).read_bytes())
                self.validate_database(root/'tracked'/f'individuals.run{run}.sqlite',root/'tracked'/name)
            self.replay(root/'tracked',root/'replay')
            self.assertEqual((root/'tracked'/'replicates.jsonl').read_bytes(),(root/'replay'/'replicates.jsonl').read_bytes())

    def test_mutations_ensembles_replay_and_tracking_neutrality(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            options=('--resources','3','--mutation-rate','1','--mutation-sigma','0.1','--trait-total','1',
                     '--terrain-per-run','--network','radial','--neighbor-radius','2','--rewire-probability','0.1',
                     '--prey-move','0.1','--predator-move','0.2')
            self.launch(root/'trace',*options,'--track-individuals')
            self.launch(root/'no-trace',*options)
            self.replay(root/'trace',root/'replay')
            for run in range(2):
                path=root/'trace'/f'run-{run:06d}'
                self.validate_database(path/'individuals.sqlite',path/'population.csv')
                self.assertEqual((path/'population.csv').read_bytes(),(root/'no-trace'/path.name/'population.csv').read_bytes())
                self.assertEqual((path/'replicates.jsonl').read_bytes(),(root/'replay'/path.name/'replicates.jsonl').read_bytes())
                fields=json.loads((path/'resources.json').read_text())['fields']
                self.assertEqual(len(fields),3)
                self.assertEqual(len({f['fingerprint'] for f in fields}),3)
                with closing(sqlite3.connect(path/'individuals.sqlite')) as db:
                    self.assertGreater(db.execute('SELECT COUNT(*) FROM species WHERE parent_species_id IS NOT NULL').fetchone()[0],0)
                    self.assertGreater(db.execute('SELECT COUNT(*) FROM movements').fetchone()[0],0)
                    for child,parent in db.execute('SELECT id,parent_species_id FROM species WHERE parent_species_id IS NOT NULL'):
                        old=[r[0] for r in db.execute('SELECT k FROM traits WHERE species_id=? ORDER BY resource',(parent,))]
                        new=[r[0] for r in db.execute('SELECT k FROM traits WHERE species_id=? ORDER BY resource',(child,))]
                        self.assertNotEqual(old,new)
                        # With three resources, two unchanged-ratio components witness proportional compensation.
                        ratios=[b/a for a,b in zip(old,new)]
                        self.assertTrue(any(abs(ratios[a]-ratios[b])<1e-12 for a in range(3) for b in range(a+1,3)))

    def test_zero_sigma_no_new_lineages_and_metadata_only_replay(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'zero'
            self.launch(path,'--resources','2','--mutation-rate','1','--mutation-sigma','0','--track-individuals','--no-output')
            for run in range(2):
                database=path/f'individuals.run{run}.sqlite'
                self.validate_database(database,None)
                with closing(sqlite3.connect(database)) as db:
                    self.assertEqual(db.execute('SELECT COUNT(*) FROM species WHERE parent_species_id IS NOT NULL').fetchone()[0],0)
            self.assertFalse(list(path.glob('*.csv')))
            self.replay(path,Path(temp)/'repeat')

    def test_pure_movement_preserves_ids_and_population(self):
        with tempfile.TemporaryDirectory() as temp:
            path=Path(temp)/'moves'
            self.launch(path,'--prey-death','0','--predator-death','0','--prey-move','1','--predator-move','1','--track-individuals')
            for run in range(2):
                database=path/f'individuals.run{run}.sqlite'
                self.validate_database(database,path/f'population.csv.run{run}.csv')
                with closing(sqlite3.connect(database)) as db:
                    self.assertEqual(db.execute('SELECT COUNT(*) FROM individuals WHERE parent_id IS NOT NULL OR death_tick IS NOT NULL').fetchone()[0],0)
                    self.assertGreater(db.execute('SELECT COUNT(*) FROM movements').fetchone()[0],0)
                    for individual,cell in db.execute('SELECT id,birth_cell FROM individuals'):
                        current=cell
                        for source,target in db.execute('SELECT from_cell,to_cell FROM movements WHERE individual_id=? ORDER BY tick',(individual,)):
                            self.assertEqual(source,current); current=target
                        self.assertEqual(current,db.execute('SELECT cell FROM individuals WHERE id=?',(individual,)).fetchone()[0])
                p=subprocess.run([sys.executable,str(ROOT/'genealogy.py'),'summary',str(database)],capture_output=True,text=True)
                self.assertEqual(p.returncode,0,p.stderr)
                self.assertEqual(json.loads(p.stdout)['longest_completed_lives'],[])

if __name__=='__main__': unittest.main()
