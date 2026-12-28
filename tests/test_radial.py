"""End-to-end radial topology, legacy parity and metadata-only replay."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]


class RadialTests(unittest.TestCase):
    def command(self, *args, ok=True):
        result = subprocess.run([sys.executable, str(ROOT/'ger_linux.py'), *map(str,args)],
                                capture_output=True, text=True, cwd=ROOT)
        if ok:
            self.assertEqual(result.returncode, 0, result.stdout+result.stderr)
        else:
            self.assertNotEqual(result.returncode, 0)
        return result

    def run_at(self, path, *extra):
        return self.command('run', '--output-format', 'csv', '--executable', ROOT/'bin/pp', '--size', 8,
                            '--prey-death', .06, '--predator-death', .01,
                            '--predator-birth', .5, '--k', 1,
                            '--hurst', .5, '--terrain-seed', 123, '--seed', 456,
                            '--runs', 2, '--steps', 20, '--threads', 2, '--batch-size', 2,
                            '--output-dir', path, *extra)

    def test_grid_parity_and_radial_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self.run_at(root/'grid')
            self.run_at(root/'radial1', '--network', 'radial', '--neighbor-radius', 1)
            grid = sorted((root/'grid').glob('*.csv'))
            self.assertTrue(grid)
            for file in grid:
                self.assertEqual(file.read_bytes(), (root/'radial1'/file.name).read_bytes())
            self.run_at(root/'radial2', '--network', 'radial', '--neighbor-radius', 2, '--terrain-per-run')
            metadata = json.loads((root/'radial2'/'ensemble.json').read_text())
            self.assertEqual(metadata['simulation']['network_degree'], 12)
            self.command('replay', root/'radial2', '--output-dir', root/'replay')
            self.assertEqual((root/'radial2'/'summary.csv').read_bytes(), (root/'replay'/'summary.csv').read_bytes())
            self.command('replay', root/'radial1', '--output-dir', root/'single-replay')
            self.assertEqual((root/'radial1'/'replicates.jsonl').read_bytes(), (root/'single-replay'/'replicates.jsonl').read_bytes())
            # Detect tampering even when all output fingerprints still exist.
            file = root/'radial1'/'experiment.json'
            value = json.loads(file.read_text()); value['simulation']['network_hash'] = '0'
            file.write_text(json.dumps(value))
            self.command('replay', root/'radial1', '--output-dir', root/'tampered', ok=False)

    def test_rewired_replay_and_seed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, seed in [('first', 123), ('same', 123), ('different', 456)]:
                self.run_at(root/name, '--network', 'radial', '--neighbor-radius', 2,
                            '--rewire-probability', .4, '--network-seed', seed, '--terrain-per-run')
            def recipe(name):
                return json.loads((root/name/'ensemble.json').read_text())['simulation']
            self.assertEqual(recipe('first')['network_hash'], recipe('same')['network_hash'])
            self.assertNotEqual(recipe('first')['network_hash'], recipe('different')['network_hash'])
            self.assertGreater(recipe('first')['network_swaps'], 0)
            self.command('replay', root/'first', '--output-dir', root/'replay')
            self.assertEqual((root/'first'/'summary.csv').read_bytes(), (root/'replay'/'summary.csv').read_bytes())

    def test_isolated_sites(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/'isolated'
            result = self.run_at(path, '--network', 'radial', '--neighbor-radius', 0)
            self.assertIn('grau=0', result.stdout)
            self.command('replay', path, '--output-dir', Path(tmp)/'repeat')


if __name__ == '__main__':
    unittest.main()
