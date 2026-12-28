"""Conditional CPU/CUDA parity for radial neighborhoods, including degree zero."""
from pathlib import Path
import subprocess
import sys
import tempfile

executable = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory() as temp:
    root = Path(temp)
    config = root/'input.i'
    config.write_text('generated\nunused\n8\n0.06\n1\n0.01\n0.5\n')
    for radius in (0, 1, 2):
        outputs = []
        for backend in ('cpu', 'cuda'):
            destination = root/f'{backend}-{radius}'
            args = [str(executable), '--input', str(config), '--generate-terrain', str(destination),
                    '--hurst', '0.5', '--terrain-seed', '123', '--seed', '456', '--runs', '2',
                    '--steps', '20', '--backend', backend, '--network', 'radial', '--neighbor-radius', str(radius),
                    '--rewire-probability', '0.3', '--network-seed', '123']
            result = subprocess.run(args, capture_output=True, text=True)
            if backend == 'cuda' and result.returncode and 'CUDA indisponível' in result.stderr:
                print('radial CUDA: SKIP (driver/device unavailable)')
                sys.exit(0)
            assert result.returncode == 0, result.stdout + result.stderr
            outputs.append({p.name:p.read_bytes() for p in destination.glob('*.csv')})
        assert outputs[0] and outputs[0] == outputs[1], radius
print('radial CPU/CUDA parity: OK')
