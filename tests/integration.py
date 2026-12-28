import csv
import pathlib
import subprocess
import sys
import tempfile

binary = str(pathlib.Path(sys.argv[1]).resolve())
with tempfile.TemporaryDirectory(prefix="pp-test-") as directory:
    root = pathlib.Path(directory)
    (root / "surface").write_text("1\n" * 64)
    config = "surface\nresult\n8\n0.1\n0.5\n0.1\n0.5\n"
    (root / "input.i").write_text(config)

    def run(*args, good=True):
        result = subprocess.run([binary, "--input", "input.i", *args], cwd=root,
                                capture_output=True, text=True)
        assert (result.returncode == 0) == good, result.stderr
        return result

    base = ["--runs", "4", "--steps", "51", "--seed", "42", "--backend", "cpu"]
    run(*base, "--threads", "1", "--batch-size", "1")
    expected = [(root / f"result.run{i}.csv").read_bytes() for i in range(4)]
    run(*base, "--threads", "2", "--batch-size", "3")
    assert expected == [(root / f"result.run{i}.csv").read_bytes() for i in range(4)]
    assert len(set(expected)) > 1
    run("--steps", "51", "--seed", "42", "--sample-every", "10")
    rows = list(csv.DictReader((root / "result").open()))
    assert [int(row["time"]) for row in rows] == [0, 10, 20, 30, 40, 50, 51]
    full = list(csv.DictReader(expected[0].decode().splitlines()))
    assert rows == [full[t] for t in [0, 10, 20, 30, 40, 50, 51]]
    for row in full:
        assert 0 <= int(row["presa"]) + int(row["predador"]) <= 64
    run("--steps", "0")
    assert len((root / "result").read_text().splitlines()) == 2
    (root / "result").unlink()
    run("--steps", "2", "--no-output")
    assert not (root / "result").exists()
    for args in [("--runs", "0"), ("--steps", "-1"), ("--backend", "bad"),
                 ("--sample-every", "0"), ("--seed", "-1"), ("--input", "missing")]:
        run(*args, good=False)
    if "--cuda" in sys.argv[2:]:
        probe = subprocess.run([binary, "--input", "input.i", "--backend", "cuda", "--steps", "0"],
                               cwd=root, capture_output=True, text=True)
        if probe.returncode and "CUDA indisponível" in probe.stderr:
            print("CUDA: SKIP (dispositivo/driver indisponível)")
        else:
            assert probe.returncode == 0, probe.stderr
            run(*base, "--backend", "cuda", "--batch-size", "3")
            assert expected == [(root / f"result.run{i}.csv").read_bytes() for i in range(4)]
            run("--backend", "cuda", "--steps", "51", "--seed", "42", "--sample-every", "10")
            assert rows == list(csv.DictReader((root / "result").open()))
            print("CUDA: CPU/GPU parity OK")
    (root / "input.i").write_text(config.replace("0.5", "nan"))
    run(good=False)
    (root / "input.i").write_text(config)
    (root / "surface").write_text("1\n")
    run(good=False)
print("integration: OK")
