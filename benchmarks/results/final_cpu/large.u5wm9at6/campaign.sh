#!/usr/bin/env bash
set -euo pipefail

if (( $# > 1 )) || [[ $# -eq 1 && "$1" != --smoke && "$1" != --large ]]; then
  printf 'Uso: bash %s [--smoke | --large]\n' "$0" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
exec "${MPI_PYTHON:-python3}" -B - "$script_dir/run_final_cpu.sh" "${1:-}" <<'PY'
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import zipfile
from datetime import datetime, timezone
from pathlib import Path

script, mode = sys.argv[1:]
mode = mode.removeprefix("--") or "full"
if mode == "large":
    n, repetitions = 200000, 1
    python_workers, mpi_workers, omp_workers = (), (8,), (1, 8)
    mpi_oversubscribe_at = None
else:
    n, repetitions = (16, 1) if mode == "smoke" else (20000, 3)
    python_workers = mpi_workers = omp_workers = (1, 2) if mode == "smoke" else (1, 2, 4, 8, 16)
    mpi_oversubscribe_at = mpi_workers[-1]
mpi = os.environ.get("MPIEXEC") or "mpirun"
compiler = os.environ.get("BH_CC") or "gcc-16"
base = Path("benchmarks/results/final_cpu")
base.mkdir(parents=True, exist_ok=True)
output = Path(tempfile.mkdtemp(prefix="campaign." if mode == "full" else f"{mode}.", dir=base))
source = output / "uniform.txt"
physics = {"G": "1", "theta": "0.5", "epsilon": "0.01", "dt": "0.00125", "steps": "1"}
arguments = [item for key, value in physics.items() for item in (f"--{key}", value)]
arguments += ["--input", str(source), "--repetitions", str(repetitions)]
mpi_affinity = ["--bind-to", "none", "--report-bindings"]
omp_settings = ["OMP_THREAD_LIMIT=16", "OMP_PROC_BIND=false"]
energy_fields = ("energy_seconds", "kinetic_initial", "potential_initial", "total_initial",
                 "kinetic_final", "potential_final", "total_final", "relative_energy_drift")
print(f"Resultados: {output}", flush=True)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def capture(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()


def save_json(name, data):
    (output / name).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(log, label, *command):
    rendered = shlex.join(command)
    print(label, flush=True)
    with (output / "commands.sh").open("a", encoding="utf-8") as stream:
        print(rendered, file=stream)
    print(f"{label}\n$ {rendered}", file=log, flush=True)
    code = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT).returncode
    print(f"exit={code}", file=log, flush=True)
    if code:
        raise subprocess.CalledProcessError(code, command)


def read_rows(name, count_key, seconds_key):
    path = output / name
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(rows, f"CSV vacío: {name}")
    for row in rows:
        require(int(row[count_key]) == n and row["input_source"] == "file"
                and Path(row["input_path"]).resolve() == source.resolve() and not row["seed"],
                f"Entrada incorrecta: {name}")
        require(all(float(row[key]) == float(value) for key, value in physics.items()),
                f"Parámetros físicos incorrectos: {name}")
        seconds = float(row[seconds_key])
        require(math.isfinite(seconds) and seconds > 0, f"Tiempo inválido: {name}")
    return rows


def verify(digest):
    timings = {}
    if python_workers:
        rows = read_rows("python.csv", "particle_count", "integration_total_median_seconds")
        expected = {("sequential", 1), *(("multiprocessing", p) for p in python_workers)}
        require(len(rows) == len(expected) and
                {(r["implementation"], int(r["processes"])) for r in rows} == expected,
                "Cobertura Python incorrecta")
        for r in rows:
            require(r["workload"] == "integration" and int(r["repetitions"]) == repetitions
                    and (r["implementation"] != "multiprocessing" or int(r["block_size"]) == 128),
                    "Carga, repeticiones o bloque Python incorrectos")
            timings[r["implementation"], int(r["processes"])] = float(r["integration_total_median_seconds"])

    expected_reps = set(range(1, repetitions + 1))
    for p in mpi_workers:
        summary = read_rows(f"mpi-p{p}-summary.csv", "N", "median_max_seconds")
        raw = read_rows(f"mpi-p{p}-raw.csv", "N", "rank_seconds")
        require(len(summary) == 1 and int(summary[0]["repetitions"]) == repetitions
                and summary[0]["warmups"] == "0", f"Resumen MPI incorrecto: P={p}")
        require(all(r["workload"] == "integration" and r["remote_kernel"] == "precomputed"
                    and int(r["processes"]) == p for r in summary + raw),
                f"Configuración MPI incorrecta: P={p}")
        require(len(raw) == repetitions * p
                and {(int(r["repetition"]), int(r["rank"])) for r in raw}
                == {(rep, rank) for rep in expected_reps for rank in range(p)},
                f"Ranks o repeticiones MPI incorrectos: P={p}")
        maxima = []
        for rep in sorted(expected_reps):
            group = [r for r in raw if int(r["repetition"]) == rep]
            maximum = max(float(r["rank_seconds"]) for r in group)
            require(all(float(r["max_seconds"]) == maximum
                        and int(r["validated_global_id_count"]) == n for r in group)
                    and sum(int(r["local_particle_count"]) for r in group) == n,
                    f"IDs, partículas o tiempos MPI incorrectos: P={p}, rep={rep}")
            maxima.append(maximum)
        require(float(summary[0]["median_max_seconds"]) == statistics.median(maxima),
                f"Mediana MPI incorrecta: P={p}")
        timings["mpi", p] = statistics.median(maxima)

    for p in omp_workers:
        omp = read_rows(f"openmp-p{p}.csv", "N", "integration_seconds")
        require(len(omp) == repetitions and {int(r["repetition"]) for r in omp} == expected_reps
                and all(r["variant"] == "openmp" and r["schedule"] == "static"
                        and int(r["threads_requested"]) == int(r["threads_used"]) == p
                        and r["status_code"] == r["exit_code"] == "0"
                        and all(math.isnan(float(r[field])) for field in energy_fields) for r in omp),
                f"Equipo, energía o cobertura OpenMP incorrectos: P={p}")
        timings["openmp", p] = statistics.median(float(r["integration_seconds"]) for r in omp)

    require(sha256(source) == digest, "La entrada cambió durante la campaña")
    native_count = int(bool(python_workers)) + 2 * len(mpi_workers) + len(omp_workers)
    require(len(list(output.glob("*.csv"))) == native_count, "Cobertura CSV incorrecta")
    with (output / "integration_summary.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("backend", "workers", "median_integration_seconds",
                         "internal_speedup", "parallel_efficiency"))
        for (backend, p), seconds in sorted(timings.items()):
            baseline = timings.get((backend, 1))
            speedup = baseline / seconds if baseline is not None else None
            writer.writerow((backend, p, seconds, speedup, speedup / p if speedup is not None else None))
    save_json("verification.json", {
        "configurations": len(timings), "integrations": len(timings) * repetitions,
        "native_csv_count": native_count, "input_sha256": digest,
    })


def main():
    shutil.copyfile(script, output / "campaign.sh")
    (output / "commands.sh").write_text("# Ejecutar desde la raíz con rutas de salida nuevas\n")
    with (output / "campaign.log").open("x", encoding="utf-8") as log:
        mpi_version = capture(mpi, "--version")
        require("Open MPI" in mpi_version or "OpenRTE" in mpi_version,
                "MPIEXEC debe apuntar a un lanzador Open MPI compatible con las opciones de afinidad")
        import mpi4py
        from mpi4py import MPI

        mpi_library = MPI.Get_library_version().strip("\x00\n ")
        require("Open MPI" in mpi_library, "MPI_PYTHON debe usar mpi4py enlazado con Open MPI")
        physical_cores = None
        if sys.platform == "darwin":
            physical_cores = int(capture("sysctl", "-n", "hw.physicalcpu"))
        save_json("environment.json", {
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "mode": mode, "N": n, "seed": 1729,
            "workers": omp_workers,
            "workers_by_backend": {"multiprocessing": python_workers, "mpi": mpi_workers,
                                   "openmp": omp_workers}, "repetitions": repetitions, "parameters": physics,
            "mpi_partition": "count", "mpi_remote_method": "tree", "mpi_kernel": "precomputed",
            "mpi_affinity": mpi_affinity, "mpi_oversubscribe_at": mpi_oversubscribe_at,
            "openmp_environment": omp_settings, "python": sys.executable,
            "python_version": sys.version, "mpi_launcher": shutil.which(mpi),
            "mpi_version": mpi_version, "mpi_library": mpi_library, "mpi4py": mpi4py.__version__,
            "compiler": capture(compiler, "--version"), "platform": platform.platform(),
            "architecture": platform.machine(), "logical_cores": os.cpu_count(),
            "physical_cores": physical_cores, "git_commit": capture("git", "rev-parse", "HEAD"),
            "git_status": capture("git", "status", "--short"),
        })
        with (output / "source.patch").open("wb") as stream:
            subprocess.run(["git", "diff", "--binary", "HEAD", "--",
                            "benchmarks", "mpi", "python", "c", ":(exclude)benchmarks/results"],
                           stdout=stream, check=True)
        run(log, "Compilación estricta C/OpenMP", "make", "-B", "-C", "c",
            f"CC={compiler}", "../build/bh_benchmark")
        run(log, "Entrada uniforme común", sys.executable, "-B", "-m", "python.sequential.distributions",
            "--distribution", "uniform", "--n", str(n), "--seed", "1729", "--output", str(source))
        digest = sha256(source)
        (output / "inputs.sha256").write_text(f"{digest}  {source.name}\n", encoding="ascii")
        if python_workers:
            run(log, f"Python secuencial y multiprocessing {python_workers}",
                sys.executable, "-B", "-m", "benchmarks.runner", "--workload", "integration",
                "--sizes", str(n), "--block-size", "128", "--processes", *map(str, python_workers),
                *arguments, "--output", str(output / "python.csv"))

        for p in mpi_workers:
            oversubscription = ["--oversubscribe"] if p == mpi_oversubscribe_at else []
            run(log, f"MPI P={p}", mpi, *mpi_affinity, *oversubscription, "-n", str(p),
                sys.executable, "-B", "-m", "benchmarks.mpi_runner",
                "--workload", "integration", "--sizes", str(n), "--warmups", "0",
                "--remote-kernel", "precomputed", *arguments,
                "--raw-output", str(output / f"mpi-p{p}-raw.csv"),
                "--summary-output", str(output / f"mpi-p{p}-summary.csv"))
        for p in omp_workers:
            run(log, f"OpenMP P={p}", "env", *omp_settings, "./build/bh_benchmark",
                "--variant", "openmp", "--n", str(n), "--threads", str(p),
                "--schedule", "static", "--skip-energy", *arguments,
                "--csv", str(output / f"openmp-p{p}.csv"))
        verify(digest)
        print("Cobertura y metadatos verificados.", file=log)

    archive = output.with_suffix(output.suffix + ".zip")
    files = sorted(path for path in output.iterdir() if path.is_file())
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in files:
            bundle.write(path, path.relative_to(output.parent))
    with zipfile.ZipFile(archive) as bundle:
        require(bundle.testzip() is None and len(bundle.namelist()) == len(files), "ZIP inválido")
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
