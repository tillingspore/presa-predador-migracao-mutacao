"""Telemetry is observational and handles independently advancing CPU replicas."""
import json
from pathlib import Path
import tempfile
import unittest

from pp_manager.telemetry import Telemetry
from monitor import render


class TelemetryTests(unittest.TestCase):
    def test_cpu_and_cuda_progress(self):
        with tempfile.TemporaryDirectory() as temp:
            destination = Path(temp) / 'result'
            telemetry = Telemetry(destination, {'side': 8, 'seed': 1000}, {'k': 1},
                                  dict(runs=3, steps=400, backend='cpu', threads=2,
                                       batch_size=3, seed=2000))
            self.assertFalse(destination.exists())
            telemetry.start(123456789)
            telemetry.line('CPU réplicas 2-2: passo 200/400; presas=11 predadores=4\n')
            telemetry.line('CPU réplicas 1-1: passo 400/400; presas=0 predadores=2\n')
            data = json.loads(telemetry.path.read_text())
            self.assertEqual(data['progress'], {'2': 200, '1': 400})
            self.assertEqual(data['populations']['2']['prey'], 11)
            self.assertIn('50.0%', render(data))
            self.assertIn('Processo não encontrado', render(data))
            telemetry.line('CUDA réplicas 1-3: passo 400/400; atividade média alvo 50%\n')
            self.assertEqual(sum(telemetry.data['progress'].values()), 1200)
            telemetry.finish(0)
            self.assertIn('100.0%', render(telemetry.data))
            destination.mkdir()
            (destination/'status.txt').write_text('aggregating\n')
            self.assertIn('Estado: aggregating', render(telemetry.data))

    def test_failure_is_not_completion(self):
        with tempfile.TemporaryDirectory() as temp:
            telemetry = Telemetry(Path(temp)/'run', {}, {}, dict(runs=1,steps=400,
                                  backend='cuda',threads=1,batch_size=1,seed=1))
            telemetry.line('CUDA réplicas 1-1: passo 200/400')
            telemetry.finish(130)
            self.assertEqual(telemetry.data['status'], 'interrupted')
            self.assertIn('50.0%', render(telemetry.data))


if __name__ == '__main__':
    unittest.main()
