"""Conditional evolutionary CUDA smoke, genealogy invariants and native replay."""
import csv
import json
from pathlib import Path
import sqlite3
from contextlib import closing
import subprocess
import sys
import tempfile

ROOT=Path(__file__).resolve().parents[1]
exe=Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as temp:
    root=Path(temp)
    for backend in ('cuda','cpu'):
        destination=root/backend
        command=[sys.executable,str(ROOT/'ger_linux.py'),'run','--output-format','sqlite','--executable',str(exe),
                 '--backend',backend,'--size','8','--prey-death','0.02','--predator-death','0.1',
                 '--predator-birth','0.2','--k','0.2','--hurst','0.5','--terrain-seed','123',
                 '--seed','456','--runs','2','--steps','40','--resources','3','--mutation-rate','0.5',
                 '--prey-move','0.1','--predator-move','0.2','--track-individuals',
                 '--output-dir',str(destination)]
        p=subprocess.run(command,text=True,capture_output=True)
        if backend=='cuda' and p.returncode and 'CUDA indisponível' in p.stdout+p.stderr:
            print('evolution CUDA: SKIP (driver/device unavailable)'); sys.exit(0)
        assert p.returncode==0,p.stdout+p.stderr
        for run in range(2):
            with closing(sqlite3.connect(destination/f'results.run{run}.sqlite')) as db:
                assert db.execute('PRAGMA integrity_check').fetchone()[0]=='ok'
                assert not db.execute('PRAGMA foreign_key_check').fetchall()
                total=db.execute('SELECT trait_total FROM run').fetchone()[0]
                assert all(abs(k-total)<1e-12 for k, in db.execute('SELECT SUM(k) FROM traits GROUP BY species_id'))
                for time,prey,predators in db.execute('SELECT * FROM population'):
                    tick=time*64
                    alive=dict(db.execute('SELECT trophic,COUNT(*) FROM individuals WHERE birth_tick<=? AND (death_tick IS NULL OR death_tick>?) GROUP BY trophic',(tick,tick)))
                    assert alive.get(1,0)==prey and alive.get(2,0)==predators
                    assert db.execute('SELECT SUM(abundance) FROM lineage_population WHERE time=?',(time,)).fetchone()[0]==prey+predators
        p=subprocess.run([sys.executable,str(ROOT/'ger_linux.py'),'replay',str(destination),'--output-dir',str(root/(backend+'-replay'))],text=True,capture_output=True)
        assert p.returncode==0,p.stdout+p.stderr
print('evolution CPU/CUDA genealogy and same-backend replay: OK (cross-backend bit identity not assumed)')
