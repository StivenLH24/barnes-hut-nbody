#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ $# -eq 1 && "$1" != --smoke ]]; then
  printf 'Uso: bash %s [--smoke]\n' "$0" >&2
  exit 2
fi
script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
exec "${MPI_PYTHON:-python3}" -B - "$script_dir/run_mpi_kernel_ab.sh" "${1:-}" <<'PY'
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

distributions = ("uniform", "colliding_clusters", "concentrated", "asymmetric")
kernels = ("baseline", "precomputed")
physics = {"G": "1", "theta": "0.5", "epsilon": "0.01", "dt": "0.00125", "steps": "2"}
steps = int(physics["steps"])
script, mode = sys.argv[1:]
smoke = mode == "--smoke"
n = 16 if smoke else 1024
base = Path("benchmarks/results/adversarial_performance")
pilot = base / "pilot.worPy6SC"
output = Path(tempfile.mkdtemp(prefix="mpi_kernel_ab.", dir=base))
print(f"Resultados: {output}", flush=True)
launcher = os.environ.get("MPIEXEC") or "mpirun"
patch_paths = ("mpi", "python/sequential", "benchmarks/mpi_runner.py",
               "benchmarks/mpi_leapfrog_diagnostic.py", "benchmarks/mpi_diagnostic.py",
               "benchmarks/runner.py", "benchmarks/physical_validation.py",
               "benchmarks/run_mpi_kernel_ab.sh")
remote_counters = (
    "remote_record_target_product", "remote_octree_nodes_built", "remote_structural_traversals",
    "remote_nodes_visited", "remote_reusable_interactions", "remote_plan_aggregates_accepted",
    "remote_plan_individual_records", "remote_aggregates_accepted",
    "remote_individual_records_evaluated", "remote_force_evaluations",
    "let_records_sent", "let_records_received", "aggregate_records_sent",
    "aggregate_records_received", "particle_records_sent", "particle_records_received",
    "bytes_sent", "bytes_received",
)
owner_fields = ("remote_force_evaluations_by_owner", "remote_shared_aggregate_evaluations_by_owner")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def capture(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def save_json(name, data):
    (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(command, log):
    rendered = shlex.join(command)
    with (output / "commands.sh").open("a", encoding="utf-8") as commands:
        print(rendered, file=commands)
    print(f"$ {rendered}", file=log, flush=True)
    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"exit={code}", file=log, flush=True)
    if code:
        raise subprocess.CalledProcessError(code, command)


def save_patch():
    untracked = subprocess.check_output(
        ["git", "ls-files", "-z", "--others", "--exclude-standard", "--", *patch_paths]
    )
    with (output / "measured-code.patch").open("wb") as stream:
        subprocess.run(["git", "diff", "--binary", "HEAD", "--", *patch_paths],
                       check=True, stdout=stream)
        for path in filter(None, untracked.split(b"\x00")):
            result = subprocess.run(
                ["git", "diff", "--no-index", "--binary", "--", "/dev/null", os.fsdecode(path)],
                stdout=stream,
            )
            require(result.returncode in (0, 1), f"No se pudo registrar el diff de {path!r}")


def prepare_inputs(log):
    published = {}
    if not smoke:
        for line in (pilot / "inputs.sha256").read_text(encoding="ascii").splitlines():
            checksum, name = line.split("  ", 1)
            require(name not in published, f"Entrada duplicada en el manifiesto del piloto: {name}")
            published[name] = checksum
    hashes = {}
    with (output / "inputs.sha256").open("x", encoding="ascii") as manifest:
        for distribution in distributions:
            relative = Path("inputs") / f"{distribution}.txt"
            destination = output / relative
            if smoke:
                run([sys.executable, "-B", "-m", "python.sequential.distributions",
                     "--distribution", distribution, "--n", str(n), "--seed", "1729",
                     "--output", str(destination)], log)
            else:
                source = pilot / relative
                require(digest(source) == published.get(relative.as_posix()),
                        f"SHA-256 del piloto incorrecto: {source}")
                run(["cp", str(source), str(destination)], log)
            checksum = digest(destination)
            if not smoke:
                require(checksum == published[relative.as_posix()], f"SHA-256 incorrecto: {destination}")
            require(sum(bool(line.strip()) for line in destination.read_bytes().splitlines()) == n,
                    f"N incorrecto en {destination}")
            hashes[distribution] = checksum
            print(f"{checksum}  {relative}", file=manifest, flush=True)
    return hashes


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    require(rows and all(None not in row and None not in row.values() for row in rows),
            f"CSV vacío o irregular: {path}")
    return rows


def finite_times(row):
    for field, value in row.items():
        if field.endswith("_seconds") and value != "":
            number = float(value)
            require(math.isfinite(number) and number >= 0, f"Tiempo inválido: {field}={value}")


def owner_values(row):
    return tuple(json.loads(row[field]) if row[field] else {} for field in owner_fields)


def validate_measurement(raw, summary, ranks, kernel, input_path, instrumented):
    for row in raw + summary:
        require(int(row["N"]) == n and int(row["processes"]) == ranks
                and row["remote_kernel"] == kernel and row["input_source"] == "file"
                and Path(row["input_path"]) == input_path and row["seed"] == ""
                and all(float(row[key]) == float(value) for key, value in physics.items()),
                f"Parámetros inesperados en {input_path}, {kernel}, P={ranks}")
        finite_times(row)
    for row in summary + (raw if instrumented else []):
        require(int(row["repetitions"]) == 1 and int(row["warmups"]) == 0,
                "Se esperaba una repetición y cero warmups")
    require(all(int(row["repetition"]) == 1 for row in raw), "Repetición inválida")

    if not instrumented:
        require(len(summary) == 1 and len(raw) == ranks
                and {int(row["rank"]) for row in raw} == set(range(ranks))
                and all(row["workload"] == "integration" for row in raw + summary)
                and all(int(row["validated_global_id_count"]) == n for row in raw)
                and sum(int(row["local_particle_count"]) for row in raw) == n,
                "Cobertura global MPI inválida")
        maximum = max(float(row["rank_seconds"]) for row in raw)
        require(maximum > 0 and all(float(row["max_seconds"]) == maximum for row in raw)
                and float(summary[0]["median_max_seconds"]) == maximum,
                "Tiempos globales MPI inconsistentes")
        return None

    evaluations = set(range(steps + 1))
    keys = {(rank, step) for rank in range(ranks) for step in evaluations}
    require(len(raw) == len(keys) and {(int(row["rank"]), int(row["step"])) for row in raw} == keys
            and len(summary) == len(evaluations)
            and {int(row["step"]) for row in summary} == evaluations,
            "Cobertura de ranks o evaluaciones inválida")
    for row in raw + summary:
        kind = "initial_force" if int(row["step"]) == 0 else "kdk_step"
        require(row["step_kind"] == kind and row["partition_mode"] == "count",
                "Fase o partición diagnóstica inválida")
    for row in raw:
        require(row["partition_mode_requested"] == row["partition_mode_used"] == "count",
                "El diagnóstico cambió de partición")
        require(float(row["step_total_seconds"]) > 0, "Tiempo de paso inválido")
    for phase in ("remote_interaction_plan_build", "remote_interaction_evaluation"):
        for row in raw:
            float(row[f"{phase}_seconds"])
        for row in summary:
            float(row[f"{phase}_max_seconds"])
            float(row[f"{phase}_mean_seconds"])
    counters = {}
    for row in raw:
        key = (int(row["rank"]), int(row["step"]))
        counters[key] = tuple(int(row[field]) for field in remote_counters) + owner_values(row)
    for row in summary:
        step = int(row["step"])
        require(int(row["particles_after_total"]) == n, "Se perdieron partículas")
        for field in remote_counters:
            require(float(row[f"{field}_total"]) == sum(
                int(record[field]) for record in raw if int(record["step"]) == step
            ), f"Total diagnóstico inconsistente: {field}, paso {step}")
    return counters


def campaign(log, hashes):
    setups = [
        ("A", "mpi_runner", (1, 2), 1 if smoke else 5),
        ("B", "mpi_leapfrog_diagnostic", (2,), 1 if smoke else 3),
    ]
    expected = {"A": 16 if smoke else 80, "B": 8 if smoke else 24}
    total = sum(expected.values())
    completed = Counter()
    paired = Counter()
    with (output / "measurements.csv").open("x", newline="", encoding="utf-8") as stream:
        ledger = csv.writer(stream)
        ledger.writerow(("measurement", "campaign", "distribution", "ranks", "pair_id",
                         "order", "position_in_pair", "kernel", "started_utc", "finished_utc",
                         "input_sha256", "raw_csv", "summary_csv"))
        stream.flush()
        for label, module, process_counts, pairs in setups:
            instrumented = label == "B"
            folder = output / ("B-instrumented" if instrumented else "A-global")
            folder.mkdir()
            for distribution in distributions:
                input_path = output / "inputs" / f"{distribution}.txt"
                for ranks in process_counts:
                    for pair in range(1, pairs + 1):
                        pair_id = f"{label}-{distribution}-p{ranks}-{pair:02d}"
                        order = kernels if pair % 2 else kernels[::-1]
                        matching_counters = {}
                        for position, kernel in enumerate(order, 1):
                            number = sum(completed.values()) + 1
                            progress = f"[{number}/{total}] {pair_id} · {ranks} ranks · {kernel}"
                            print(progress, flush=True)
                            print(progress, file=log, flush=True)
                            raw = folder / f"{pair_id}-{kernel}-raw.csv"
                            summary = folder / f"{pair_id}-{kernel}-summary.csv"
                            extra = (["--particles", str(n), "--partition-mode", "count"] if instrumented
                                     else ["--workload", "integration", "--sizes", str(n)])
                            command = [launcher, "-n", str(ranks), sys.executable, "-B",
                                       "-m", f"benchmarks.{module}", *extra,
                                       "--remote-kernel", kernel, "--input", str(input_path),
                                       "--warmups", "0", "--repetitions", "1",
                                       "--raw-output", str(raw), "--summary-output", str(summary)]
                            for parameter, value in physics.items():
                                command.extend((f"--{parameter}", value))
                            started = timestamp()
                            run(command, log)
                            counters = validate_measurement(
                                read_rows(raw), read_rows(summary), ranks, kernel, input_path, instrumented
                            )
                            matching_counters[kernel] = counters
                            completed[label] += 1
                            ledger.writerow((number, label, distribution, ranks, pair_id,
                                             "AB" if pair % 2 else "BA", position, kernel,
                                             started, timestamp(), hashes[distribution],
                                             raw.relative_to(output), summary.relative_to(output)))
                            stream.flush()
                        for key, counters in (matching_counters["baseline"] or {}).items():
                            experimental = matching_counters["precomputed"][key]
                            fields = (*remote_counters, *owner_fields)
                            differences = [field for field, left, right in zip(fields, counters, experimental)
                                           if left != right]
                            require(not differences, f"{pair_id}, rank/paso {key}: difieren {differences}")
                        paired[label] += 1
    require(completed == expected and all(paired[label] * 2 == count for label, count in expected.items())
            and sum(1 for path in output.glob("*/*.csv")) == 2 * total, "Campaña incompleta")
    for distribution, checksum in hashes.items():
        require(digest(output / "inputs" / f"{distribution}.txt") == checksum,
                f"La entrada cambió durante la campaña: {distribution}")
    save_json("verification.json", {
        "integrations": dict(completed), "complete_pairs": dict(paired),
        "diagnostic_force_evaluations": completed["B"] * (steps + 1),
        "diagnostic_rank_rows": completed["B"] * (steps + 1) * 2,
        "native_csv_files": 2 * total, "diagnostic_pairs_with_equal_remote_counters": paired["B"],
        "input_hashes_verified": hashes,
    })


def main():
    shutil.copyfile(script, output / "campaign.sh")
    (output / "inputs").mkdir()
    (output / "commands.sh").write_text("# Ejecutar desde la raíz del repositorio\n", encoding="utf-8")
    with (output / "campaign.log").open("x", encoding="utf-8") as log:
        from mpi4py import MPI
        import mpi4py

        save_json("environment.json", {
            "timestamp_utc": timestamp(), "mode": "smoke" if smoke else "full", "N": n,
            "parameters": physics, "partition": "count", "remote_method": "tree",
            "input_origin": "generated for smoke" if smoke else str(pilot / "inputs"),
            "seed": 1729, "python": sys.executable, "python_version": sys.version,
            "mpi4py_version": mpi4py.__version__, "mpi_library": MPI.Get_library_version().strip(),
            "mpiexec": launcher, "mpiexec_path": shutil.which(launcher),
            "mpiexec_version": capture(launcher, "--version"),
            "system": platform.platform(), "architecture": platform.machine(),
            "logical_cores": os.cpu_count(), "git_commit": capture("git", "rev-parse", "HEAD"),
            "git_status": capture("git", "status", "--short"),
        })
        save_patch()
        hashes = prepare_inputs(log)
        campaign(log, hashes)
        print("Cobertura, hashes y pares verificados.", file=log)

    archive = output.with_suffix(output.suffix + ".zip")
    files = {str(path.relative_to(output.parent)): path for path in output.rglob("*") if path.is_file()}
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as package:
        for name, path in sorted(files.items()):
            package.write(path, name)
    with zipfile.ZipFile(archive) as package:
        require(set(package.namelist()) == set(files) and package.testzip() is None,
                f"ZIP incompleto o corrupto: {archive}")
    print(f"ZIP verificado: {archive}")


try:
    main()
except (OSError, ValueError, KeyError, ImportError, subprocess.CalledProcessError) as error:
    message = f"ERROR: {error}. Resultados parciales en {output}."
    with (output / "campaign.log").open("a", encoding="utf-8") as log:
        print(message, file=log)
    print(message, file=sys.stderr)
    sys.exit(error.returncode if isinstance(error, subprocess.CalledProcessError)
             and error.returncode > 0 else 1)
PY
