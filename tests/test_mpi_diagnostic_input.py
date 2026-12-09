import copy
import csv
import hashlib
import io
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from mpi4py import MPI

from benchmarks import mpi_diagnostic, mpi_leapfrog_diagnostic
from benchmarks.runner import generate_particles
from python.sequential.initial_conditions import load_initial_conditions


MODULES = ((mpi_diagnostic, []), (mpi_leapfrog_diagnostic, ["--steps", "2"]))
LET_PHASES = ("let_pack", "mpi_buffer_preparation", "mpi_exchange",
              "let_reconstruction_validation")


class DiagnosticInputTests(unittest.TestCase):
    def setUp(self):
        self.comm = MPI.COMM_WORLD
        self.rank = self.comm.Get_rank()
        directory = None
        if self.rank == 0:
            temporary = tempfile.TemporaryDirectory()
            self.addCleanup(temporary.cleanup)
            directory = temporary.name
        self.directory = Path(self.comm.bcast(directory, root=0))
        self.path = self.directory / "particles.txt"

    def _args(self, module, extra):
        raw = self.directory / f"{module.__name__}-raw.csv"
        summary = self.directory / f"{module.__name__}-summary.csv"
        return raw, summary, [
            "--raw-output", str(raw), "--summary-output", str(summary),
            "--repetitions", "2", "--warmups", "1", *extra,
        ]

    @staticmethod
    def _rows(path):
        with path.open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))

    def test_external_state_metadata_repetitions_and_empty_rank(self):
        # N=1 leaves a rank empty at P=2. Nonzero velocity detects a reused final state.
        contents = b"-2 0 1 0.25 -0.5 0 0.75\n"
        if self.rank == 0:
            self.path.write_bytes(contents)
        self.comm.Barrier()
        results = []
        for module, extra in MODULES:
            raw, summary, args = self._args(module, extra)
            expected = ([[-2.0, 0.0, 1.0]], [[0.25, -0.5, 0.0]], [0.75])
            states = []
            trial = module.run_diagnostic_trial

            def record(comm, state, *args, **kwargs):
                states.append(copy.deepcopy(state))
                return trial(comm, state, *args, **kwargs)

            with (patch.object(module, "run_diagnostic_trial", side_effect=record),
                  patch.object(mpi_diagnostic, "load_initial_conditions", wraps=load_initial_conditions) as load,
                  redirect_stdout(io.StringIO())):
                source_args = ["--input", str(self.path)]
                if module is mpi_leapfrog_diagnostic:
                    source_args += ["--particles", "1"]
                module.main(args + source_args)
            results.append((module, raw, summary, states, load.call_count, expected))
        for module, raw, summary, states, calls, expected in results:
            self.assertEqual(calls, int(self.rank == 0))
            self.assertEqual(states, [expected if self.rank == 0 else None] * 3)
            if self.rank != 0:
                continue
            raw_rows, summary_rows = self._rows(raw), self._rows(summary)
            self.assertEqual({row["repetition"] for row in raw_rows}, {"1", "2"})
            for row in raw_rows + summary_rows:
                self.assertEqual((row["N"], row["seed"], row["input_source"], row["input_path"]),
                                 ("1", "", "file", str(self.path)))
                self.assertEqual(row["state_sha256"], hashlib.sha256(contents).hexdigest())
            if module is mpi_leapfrog_diagnostic:
                self.assertEqual({row["step"] for row in raw_rows}, {"0", "1", "2"})
                count_field = "particles_after"
                for phase in LET_PHASES:
                    self.assertTrue(any(float(row[f"{phase}_seconds"]) > 0 for row in raw_rows))
                    for row in summary_rows:
                        values = [float(datum[f"{phase}_seconds"]) for datum in raw_rows
                                  if (datum["step"], datum["repetition"]) == (row["step"], row["repetition"])]
                        self.assertAlmostEqual(float(row[f"{phase}_max_seconds"]), max(values))
                        self.assertAlmostEqual(float(row[f"{phase}_mean_seconds"]), sum(values) / len(values))
            else:
                count_field = "local_particle_count"
            if self.comm.Get_size() > 1:
                self.assertTrue(any(row[count_field] == "0" for row in raw_rows))

    def test_historical_generation_and_checksum(self):
        state = generate_particles(4, 7)
        canonical = "".join(" ".join(format(value, ".17g") for value in (*p, *v, m)) + "\n"
                            for p, v, m in zip(*state, strict=True))
        digest = hashlib.sha256(canonical.encode("ascii")).hexdigest()
        outputs = []
        for module, extra in MODULES:
            raw, summary, args = self._args(module, extra)
            with redirect_stdout(io.StringIO()):
                module.main(args + ["--particles", "4", "--seed", "7"])
            outputs.extend((raw, summary))
        if self.rank == 0:
            for path in outputs:
                for row in self._rows(path):
                    self.assertEqual((row["N"], row["seed"], row["input_source"], row["input_path"],
                                      row["state_sha256"]), ("4", "7", "generated", "", digest))

    def test_invalid_external_input_exits_on_all_ranks(self):
        cases = (
            (None, [], "particles.txt"),
            ("0 0 0", [], "Línea 1"),
            ("", [], "no contiene partículas"),
            ("0 0 0 0 0 0 1\n", ["--particles", "2"], "contiene 1 partículas"),
            ("0 0 0 0 0 0 1\n", ["--seed", "1729"], "--seed solo se usa"),
        )
        observed = []
        for contents, extra, message in cases:
            if self.rank == 0 and contents is not None:
                self.path.write_text(contents, encoding="ascii")
            self.comm.Barrier()
            for module, native in MODULES:
                raw, summary, args = self._args(module, native)
                with redirect_stderr(io.StringIO()) as stderr:
                    with self.assertRaises(SystemExit) as caught:
                        module.main(args + ["--input", str(self.path), *extra])
                observed.append((caught.exception.code, stderr.getvalue(), message, raw, summary))
        for code, stderr, message, raw, summary in observed:
            self.assertNotEqual(code, 0)
            if self.rank == 0:
                self.assertIn(message, stderr)
                self.assertFalse(raw.exists())
                self.assertFalse(summary.exists())
            else:
                self.assertEqual(stderr, "")
