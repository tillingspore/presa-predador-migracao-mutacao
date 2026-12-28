import json
import pathlib
import subprocess
import sys
import tempfile

binary = pathlib.Path(sys.argv[1]).resolve()
replay = pathlib.Path(__file__).resolve().parents[1] / "replay.py"
with tempfile.TemporaryDirectory(prefix="pp-generated-") as temporary:
    root = pathlib.Path(temporary)
    config = "nonexistent.dat\nignored.csv\n8\n0.1\n0.5\n0.1\n0.5\n"
    (root / "input.i").write_text(config)

    def run(*args, good=True):
        result = subprocess.run([str(binary), "--input", "input.i", *map(str, args)],
                                cwd=root, capture_output=True, text=True)
        assert (result.returncode == 0) == good, result.stderr
        return result

    base = ["--hurst", "0.1", "--terrain-seed", "-51", "--seed", "42",
            "--steps", "37", "--runs", "3", "--threads", "2", "--sample-every", "5"]
    run("--generate-terrain", "original", *base)
    original = root / "original"
    assert (original / "status.txt").read_text() == "complete\n"
    metadata = json.loads((original / "experiment.json").read_text())
    assert metadata["simulation"]["seed"] == "42"
    assert metadata["terrain"]["seed"] == str((1 << 64) - 51)
    assert metadata["schema"] == 2
    assert metadata["terrain"]["storage"] == "regenerate-from-metadata"
    assert metadata["biology"]["k"] == 0.5
    assert not (original / "terrain.dat").exists()
    assert not (original / "input.i").exists()
    assert len((original / "replicates.jsonl").read_text().splitlines()) == 3
    assert not (root / "ignored.csv").exists()
    expected = [(original / f"population.csv.run{i}.csv").read_bytes() for i in range(3)]
    run("--generate-terrain", "original", *base, good=False)
    assert expected == [(original / f"population.csv.run{i}.csv").read_bytes() for i in range(3)]
    # Replay after moving the archive: ignore absolute paths from the old input.i.
    moved = root / "moved archive"
    original.rename(moved)
    # Only metadata is retained; not even the old CSVs are needed for replay verification.
    for csv in moved.glob("*.csv"):
        csv.unlink()
    result = subprocess.run([sys.executable, str(replay), str(moved), "--output-dir", str(root / "repeat"),
                             "--executable", str(binary)], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert expected == [(root / "repeat" / f"population.csv.run{i}.csv").read_bytes() for i in range(3)]
    run("--generate-terrain", "same-terrain", *base, "--seed", "43")
    assert metadata["terrain"]["fingerprint"] == json.loads((root / "same-terrain/experiment.json").read_text())["terrain"]["fingerprint"]
    assert expected != [(root / "same-terrain" / f"population.csv.run{i}.csv").read_bytes() for i in range(3)]
    run("--generate-terrain", "different-terrain", *base, "--terrain-seed", "52")
    assert metadata["terrain"]["fingerprint"] != json.loads((root / "different-terrain/experiment.json").read_text())["terrain"]["fingerprint"]
    run("--generate-terrain", "no-csv", *base, "--no-output", "--terrain-periodic")
    assert not list((root / "no-csv").glob("*.csv"))
    assert not (root / "no-csv/terrain.dat").exists()
    assert (root / "no-csv/experiment.json").is_file()
    assert all(json.loads(line)["csv_fnv1a64"] is None
               for line in (root / "no-csv/replicates.jsonl").read_text().splitlines())
    assert not list(root.glob("*/terrain.dat"))
    manifest = moved / "experiment.json"
    def reject_replay(changed, target, message):
        manifest.write_text(json.dumps(changed))
        result = subprocess.run([sys.executable, str(replay), str(moved), "--output-dir", str(root / target),
                                 "--executable", str(binary)], capture_output=True, text=True)
        assert result.returncode != 0 and message in result.stderr, result.stderr
        assert not (root / target).exists()
        manifest.write_text(json.dumps(metadata))
    changed = json.loads(json.dumps(metadata))
    changed["terrain"]["fingerprint"] = "0" * 16
    reject_replay(changed, "bad-fingerprint", "diverge")
    changed = json.loads(json.dumps(metadata))
    changed["build"]["executable"] = "0" * 16
    reject_replay(changed, "bad-build", "diferem")
    # A changed population seed passes terrain verification, but results must fail comparison.
    changed = json.loads(json.dumps(metadata))
    changed["simulation"]["seed"] = "99"
    manifest.write_text(json.dumps(changed))
    result = subprocess.run([sys.executable, str(replay), str(moved), "--output-dir", str(root / "bad-population"),
                             "--executable", str(binary)], capture_output=True, text=True)
    assert result.returncode != 0 and "Resultados regenerados diferem" in result.stderr
    assert (root / "bad-population/status.txt").read_text() == "verification-failed\n"
    manifest.write_text(json.dumps(metadata))
    for args in [("--generate-terrain", "bad"), ("--hurst", "0.1"),
                 ("--generate-terrain", "bad", "--hurst", "nan", "--terrain-seed", "1")]:
        run(*args, good=False)
    assert not (root / "bad").exists()
    (root / "input.i").write_text(config.replace("\n0.5\n", "\n0\n", 1))
    run("--generate-terrain", "bad-k", *base, good=False)
    assert not (root / "bad-k").exists()
    # Reject extra values, which previously could hide concatenated grids/XYZ files.
    (root / "input.i").write_text(config.replace("nonexistent.dat", "extra.dat"))
    (root / "extra.dat").write_text("1\n" * 65)
    run("--steps", "0", good=False)
print("generated terrain + archived replay: OK")
