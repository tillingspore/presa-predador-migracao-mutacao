"""A native batch must match independent executions, including tail batches and replay."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()
with tempfile.TemporaryDirectory(prefix="pp-native-batch-") as temporary:
    root = Path(temporary)
    config = root / "input.i"

    def execute(*args, good=True):
        result = subprocess.run([str(binary), "--input", str(config), *map(str, args)],
                                capture_output=True, text=True)
        assert (result.returncode == 0) == good, result.stderr
        return result

    gpu_available = False
    # Non-powers of two and a seed that wraps around uint64 also exercise indexing.
    for side in (1, 3, 8):
        config.write_text(f"generated\nunused\n{side}\n0.1\n0.5\n0.1\n0.5\n")
        base = ["--hurst", 0.1, "--terrain-seed", (1 << 64) - 2,
                "--seed", (1 << 64) - 3, "--steps", 19, "--sample-every", 4, "--terrain-periodic"]
        expected, fields = [], []
        for index in range(5):
            path = root / f"single-{side}-{index}"
            execute(*base, "--generate-terrain", path,
                    "--terrain-seed", ((1 << 64) - 2 + index) % (1 << 64),
                    "--seed", ((1 << 64) - 3 + index) % (1 << 64), "--backend", "cpu")
            expected.append((path / "population.csv").read_bytes())
            fields.append(json.loads((path / "experiment.json").read_text())["terrain"]["fingerprint"])
        hashes = root / "hashes.txt"
        hashes.write_text("\n".join(fields) + "\n")
        for size, threads in [(1, 1), (2, 3), (5, 2)]:
            path = root / f"batch-{side}-{size}"
            execute(*base, "--generate-terrain", path, "--terrain-per-run", "--runs", 5,
                    "--batch-size", size, "--threads", threads, "--backend", "cpu",
                    "--expected-terrain-hashes", hashes)
            for index in range(5):
                child = path / f"run-{index:06d}"
                assert (child / "population.csv").read_bytes() == expected[index]
                assert json.loads((child / "experiment.json").read_text())["terrain"]["fingerprint"] == fields[index]
            assert not list(path.rglob("*.dat"))
        bad = root / f"bad-{side}"
        hashes.write_text("\n".join(["0" * 16] + fields[1:]) + "\n")
        result = execute(*base, "--generate-terrain", bad, "--terrain-per-run", "--runs", 5,
                         "--batch-size", 2, "--expected-terrain-hashes", hashes, good=False)
        assert "diverge" in result.stderr
        assert not list(bad.rglob("*.csv"))
        assert (bad / "status.txt").read_text() == "failed\n"
        if "--cuda" in sys.argv[2:]:
            probe = subprocess.run(
                [str(binary), "--input", str(config), "--backend", "cuda", "--steps", "0",
                 "--generate-terrain", str(root / f"probe-{side}"), "--hurst", "0.1", "--terrain-seed", "42"],
                capture_output=True, text=True)
            if probe.returncode and "CUDA indisponível" in probe.stderr:
                print(f"CUDA parity L={side}: SKIP (driver/device unavailable)")
            else:
                assert probe.returncode == 0, probe.stderr
                gpu_available = True
                hashes.write_text("\n".join(fields) + "\n")
                for size in (2, 5):
                    path = root / f"gpu-{side}-{size}"
                    execute(*base, "--generate-terrain", path, "--terrain-per-run", "--runs", 5,
                            "--batch-size", size, "--backend", "cuda", "--expected-terrain-hashes", hashes)
                    for index in range(5):
                        assert (path / f"run-{index:06d}/population.csv").read_bytes() == expected[index]
    if gpu_available:
        # >16 replicas exercises multiple transpose tiles and a partial final batch.
        for backend in ("cpu", "cuda"):
            execute("--hurst", 0.5, "--terrain-seed", 17, "--seed", 42, "--steps", 9,
                    "--generate-terrain", root / f"wide-{backend}", "--terrain-per-run", "--runs", 19,
                    "--batch-size", 17, "--backend", backend)
        for index in range(19):
            name = f"run-{index:06d}/population.csv"
            assert (root / "wide-cpu" / name).read_bytes() == (root / "wide-cuda" / name).read_bytes()
    # No-output still creates complete individual metadata; zero steps emits only initial state.
    execute("--hurst", 0.1, "--terrain-seed", 1, "--generate-terrain", root / "empty",
            "--terrain-per-run", "--runs", 3, "--steps", 0, "--no-output", "--batch-size", 2)
    assert not list((root / "empty").rglob("*.csv"))
    assert len(list((root / "empty").rglob("replicates.jsonl"))) == 3
print("native independent batches: OK")
