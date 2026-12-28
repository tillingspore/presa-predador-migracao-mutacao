import csv
import statistics
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from pp_manager import core


class ManagerTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="pp-manager-test-")
        self.addCleanup(self.temporary.cleanup)
        self.work = Path(self.temporary.name)
        self.binary = ROOT / "bin/pp"
        self.recipe = ["--size", "8", "--prey-death", "0.1", "--k", "0.5",
                       "--predator-death", "0.1", "--predator-birth", "0.5",
                       "--seed", "42", "--steps", "21", "--runs", "3", "--threads", "2"]

    def call(self, *arguments, good=True):
        if arguments and arguments[0] == "run":
            arguments = (arguments[0], "--output-format", "csv", *arguments[1:])
        result = subprocess.run([sys.executable, str(ROOT / "ger_linux.py"), *map(str, arguments)],
                                cwd=self.work, capture_output=True, text=True,
                                env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
        self.assertEqual(result.returncode == 0, good, result.stdout + result.stderr)
        return result

    def csvs(self, folder):
        return [p.read_bytes() for p in sorted(folder.glob("population*.csv"))]

    def test_generated_run_replay_and_listing(self):
        # Spaces and shell metacharacters are ordinary filenames, never executed.
        destination = self.work / "experiment ; $test"
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 19,
                  "--output-dir", destination, "--executable", self.binary)
        self.assertFalse(list(destination.glob("*.dat")))
        self.assertEqual((destination / "status.txt").read_text(), "complete\n")
        self.assertTrue((destination / "run.log").exists())
        metadata = json.loads((destination / "experiment.json").read_text())
        self.assertEqual(metadata["schema"], 2)
        self.assertEqual(metadata["simulation"]["gpu_duty_cycle"], 0.5)
        self.call("replay", destination, "--output-dir", self.work / "repeat")
        self.assertEqual(self.csvs(destination), self.csvs(self.work / "repeat"))
        self.assertIn("complete", self.call("list", "--root", self.work).stdout)
        inspected = json.loads(self.call("inspect", destination).stdout)
        self.assertEqual(inspected["metadata"]["terrain"]["seed"], "19")
        self.call("replay", destination, "--output-dir", self.work / "wrong-backend", "--backend", "cuda", good=False)
        self.assertFalse((self.work / "wrong-backend").exists())
        before = self.csvs(destination)
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 19,
                  "--output-dir", destination, good=False)
        self.assertEqual(before, self.csvs(destination))

    def test_external_input_relocation_and_integrity(self):
        terrain = self.work / "terrain.dat"
        terrain.write_text("1\n" * 64)
        config = self.work / "input.i"
        config.write_text(f"{terrain}\nignored.csv\n8\n0.1\n0.5\n0.1\n0.5\n")
        original = self.work / "external"
        self.call("run", "--input", config, "--steps", 23, "--seed", 91, "--runs", 2,
                  "--backend", "auto", "--executable", self.binary, "--output-dir", original)
        metadata = json.loads((original / "experiment.json").read_text())
        self.assertEqual(metadata["schema"], 3)
        self.assertEqual(metadata["simulation"]["backend"], "cpu")
        self.assertFalse(list(original.glob("*.dat")))
        self.call("replay", original, "--output-dir", self.work / "repeat")
        self.assertEqual(self.csvs(original), self.csvs(self.work / "repeat"))
        moved = self.work / "relocated.dat"
        terrain.rename(moved)
        self.call("replay", original, "--output-dir", self.work / "moved", "--terrain", moved)
        self.assertEqual(self.csvs(original), self.csvs(self.work / "moved"))
        moved.write_text("0.5\n" * 64)
        self.call("replay", original, "--output-dir", self.work / "changed", "--terrain", moved, good=False)
        self.assertFalse((self.work / "changed").exists())

    def test_failed_cuda_is_logged_without_cpu_fallback(self):
        target = self.work / "failure"
        result = self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 19,
                          "--backend", "cuda", "--executable", self.binary,
                          "--output-dir", target, good=False)
        self.assertIn("CUDA indisponível", result.stdout)
        self.assertEqual((target / "status.txt").read_text(), "failed\n")
        command = json.loads((target / "manager.json").read_text())["command"]
        self.assertEqual(command[command.index("--backend") + 1], "cuda")
        self.assertIn("CUDA indisponível", (target / "run.log").read_text())
        self.assertIn("failed", self.call("list", "--root", self.work).stdout)

    def test_metadata_only_and_validation(self):
        target = self.work / "metadata"
        self.call("run", *self.recipe, "--hurst", 0.5, "--terrain-seed", -51, "--terrain-periodic",
                  "--no-output", "--executable", self.binary, "--output-dir", target)
        self.assertFalse(list(target.glob("*.csv")))
        self.assertFalse(list(target.glob("*.dat")))
        self.call("replay", target, "--output-dir", self.work / "repeat")
        self.assertEqual((target / "replicates.jsonl").read_bytes(),
                         (self.work / "repeat/replicates.jsonl").read_bytes())
        self.call("run", "--output-dir", self.work / "missing", good=False)
        self.call("run", *self.recipe, "--hurst", 0.1, "--output-dir", self.work / "missing", good=False)
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 1,
                  "--k", "nan", "--output-dir", self.work / "invalid", good=False)
        self.assertFalse((self.work / "invalid").exists())
        self.assertFalse(list(self.work.glob(".*.working")))

    def test_replay_finds_preserved_binary_without_rebuilding(self):
        metadata = {"simulation": {"backend": "cpu"}, "build": core.identity(self.binary)}
        fake_root = self.work / "project"
        archive = fake_root / "bin/archive"
        archive.mkdir(parents=True)
        wrong = fake_root / "bin/pp"
        wrong.write_text('#!/bin/sh\nprintf "{}\\n"\n')
        wrong.chmod(0o755)
        preserved = archive / "pp-original"
        shutil.copy2(self.binary, preserved)
        with patch.object(core, "ROOT", fake_root):
            self.assertEqual(core.executable_for_replay(metadata), preserved.resolve())

    def test_archive_tool_preserves_bytes_and_deduplicates(self):
        executable = self.work / "bin/pp"
        executable.parent.mkdir()
        shutil.copy2(self.binary, executable)
        before = hashlib.sha256(executable.read_bytes()).digest()
        for _ in range(2):
            subprocess.run([sys.executable, str(ROOT / "tools/archive_binary.py"), str(executable)], check=True)
        archives = list((executable.parent / "archive").iterdir())
        self.assertEqual(len(archives), 1)
        self.assertEqual(hashlib.sha256(archives[0].read_bytes()).digest(), before)
        self.assertEqual(hashlib.sha256(executable.read_bytes()).digest(), before)

    def test_independent_terrains_aggregate_and_replay(self):
        first = self.work / "ensemble"
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 100,
                  "--terrain-per-run", "--jobs", 2, "--runs", 4, "--sample-every", 5,
                  "--output-dir", first, "--executable", self.binary)
        metadata = json.loads((first / "ensemble.json").read_text())
        self.assertEqual(metadata["simulation"]["runs"], 4)
        self.assertEqual(metadata["execution"], "native-batch-v1")
        self.assertFalse(list(first.glob("*.launch.log")))
        curves, signatures = [], []
        for index in range(4):
            folder = first / f"run-{index:06d}"
            child = json.loads((folder / "experiment.json").read_text())
            self.assertEqual(child["terrain"]["seed"], str(100 + index))
            self.assertEqual(child["simulation"]["seed"], str(42 + index))
            self.assertEqual(child["simulation"]["runs"], 1)
            signatures.append(child["terrain"]["fingerprint"])
            with (folder / "population.csv").open() as stream:
                curves.append(list(csv.DictReader(stream)))
        self.assertEqual(len(set(signatures)), 4)
        self.assertFalse(list(first.rglob("*.dat")))
        with (first / "summary.csv").open() as stream:
            summary = list(csv.DictReader(stream))
        self.assertEqual([int(row["time"]) for row in summary], [0, 5, 10, 15, 20, 21])
        for sample, row in enumerate(summary):
            self.assertEqual(int(row["n"]), 4)
            for field in ("presa", "predador"):
                values = [int(curve[sample][field]) for curve in curves]
                self.assertAlmostEqual(float(row[field + "_media"]), statistics.mean(values))
                self.assertAlmostEqual(float(row[field + "_dp"]), statistics.stdev(values))
        expected = (first / "summary.csv").read_bytes()
        for path in first.glob("run-*/population.csv"):
            path.unlink()
        self.call("replay", first, "--output-dir", self.work / "repeated", "--jobs", 2)
        self.assertEqual(expected, (self.work / "repeated/summary.csv").read_bytes())
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 100,
                  "--terrain-per-run", "--jobs", 1, "--threads", 1, "--batch-size", 2, "--runs", 4, "--sample-every", 5,
                  "--output-dir", self.work / "serial", "--executable", self.binary)
        self.assertEqual(expected, (self.work / "serial/summary.csv").read_bytes())

    def test_independent_terrain_failure_does_not_average_partial_results(self):
        target = self.work / "failed-ensemble"
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 100,
                  "--terrain-per-run", "--jobs", 2, "--backend", "cuda",
                  "--output-dir", target, "--executable", self.binary, good=False)
        self.assertEqual((target / "status.txt").read_text(), "failed\n")
        self.assertFalse((target / "summary.csv").exists())

    def test_independent_terrain_metadata_only(self):
        target = self.work / "ensemble-only-metadata"
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 100,
                  "--terrain-per-run", "--jobs", 2, "--no-output",
                  "--output-dir", target, "--executable", self.binary)
        self.assertFalse(list(target.rglob("*.csv")))
        self.assertFalse(list(target.rglob("*.dat")))
        self.call("replay", target, "--output-dir", self.work / "repeated", "--jobs", 2)
        self.assertEqual((self.work / "repeated/status.txt").read_text(), "complete\n")

    def test_gpu_duty_cycle_validation_and_preservation(self):
        target = self.work / "paced"
        self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 17,
                  "--gpu-duty-cycle", 0.25, "--output-dir", target, "--executable", self.binary)
        self.assertEqual(core.read_metadata(target)["simulation"]["gpu_duty_cycle"], 0.25)
        self.call("replay", target, "--output-dir", self.work / "repeated")
        self.assertEqual(core.read_metadata(self.work / "repeated")["simulation"]["gpu_duty_cycle"], 0.25)
        self.assertEqual(self.csvs(target), self.csvs(self.work / "repeated"))
        for value in ("0", "-0.5", "1.1", "nan"):
            self.call("run", *self.recipe, "--hurst", 0.1, "--terrain-seed", 17,
                      "--gpu-duty-cycle", value, "--output-dir", self.work / "invalid-duty", good=False)
        self.assertFalse((self.work / "invalid-duty").exists())

    def test_help_and_import_do_not_start_simulations(self):
        result = self.call("--help")
        self.assertIn("replay", result.stdout)
        self.assertIn("doctor", result.stdout)
        result = subprocess.run([sys.executable, "-c",
            f"import sys; sys.path.insert(0, {str(ROOT)!r}); import ger_linux"],
            cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stdout, "")
        self.assertEqual(list(self.work.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
