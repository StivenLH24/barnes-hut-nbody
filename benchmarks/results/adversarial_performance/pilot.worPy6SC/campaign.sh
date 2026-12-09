#!/usr/bin/env bash
set -euo pipefail

mode=pilot
n=1024
repetitions=3
case "${1:-}" in
  "") ;;
  --smoke) mode=smoke; n=16; repetitions=1 ;;
  *) printf 'Usage: bash %s [--smoke]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Usage: bash %s [--smoke]\n' "$0" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python="${MPI_PYTHON:-python3}"
launcher="${MPIEXEC:-mpirun}"
compiler="${BH_CC:-gcc-16}"
base=benchmarks/results/adversarial_performance
mkdir -p "$base"
output="$(mktemp -d "$base/$mode.XXXXXXXX")"
printf 'Resultados: %s\n' "$output"
commands="$output/commands.sh"
log="$output/campaign.log"
printf '# Ejecutar desde la raíz del repositorio. Las rutas de salida ya existen tras una corrida exitosa.\n' > "$commands"

record() {
  printf '%q ' "$@" >> "$commands"
  printf '\n' >> "$commands"
}

run() {
  local code
  record "$@"
  printf 'INICIO '
  printf '%q ' "$@"
  printf '\n'
  if "$@" >> "$log" 2>&1; then
    printf 'OK\n' >> "$log"
  else
    code=$?
    printf 'ERROR (%s): %s. Consulta %s\n' "$code" "$*" "$log" | tee -a "$log" >&2
    exit "$code"
  fi
}

cp "$script_dir/run_adversarial_performance.sh" "$output/campaign.sh"
mkdir "$output/inputs" "$output/csv"
distributions=(uniform colliding_clusters concentrated asymmetric)
physics=(--theta 0.5 --epsilon 0.01 --G 1 --dt 0.00125 --steps 2 --repetitions "$repetitions")

run "$python" -B - "$output/environment.json" "$mode" "$n" "$repetitions" "$launcher" "$compiler" <<'PY'
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

path, mode, n, repetitions, launcher, compiler = sys.argv[1:]

def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

def physical_cores():
    try:
        if sys.platform == "darwin":
            return int(command("sysctl", "-n", "hw.physicalcpu"))
        if sys.platform.startswith("linux"):
            pairs = {line for line in command("lscpu", "-p=Socket,Core").splitlines()
                     if line and not line.startswith("#")}
            return len(pairs) or None
    except (OSError, subprocess.CalledProcessError, ValueError):
        pass
    return None

data = {
    "mode": mode, "N": int(n), "repetitions": int(repetitions), "seed": 1729,
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "parameters": {"G": 1, "theta": 0.5, "epsilon": 0.01, "dt": 0.00125, "steps": 2,
                   "block_size": 128, "mpi_partition_mode": "count", "mpi_warmups": 0,
                   "openmp_schedule": "static", "openmp_thread_limit": 2},
    "python_executable": sys.executable, "python_version": sys.version,
    "mpi_launcher": launcher, "mpi_version": command(launcher, "--version"),
    "gcc_executable": compiler, "gcc_version": command(compiler, "--version"),
    "system": platform.platform(), "architecture": platform.machine(),
    "logical_cores": os.cpu_count(), "physical_cores": physical_cores(),
    "git_commit": command("git", "rev-parse", "HEAD"),
    "git_status_tracked": command("git", "status", "--short", "--untracked-files=no"),
}
with Path(path).open("x", encoding="utf-8") as stream:
    json.dump(data, stream, indent=2)
    stream.write("\n")
PY

run make -B -C c "CC=$compiler" ../build/bh_benchmark

for distribution in "${distributions[@]}"; do
  run "$python" -B -m python.sequential.distributions --distribution "$distribution" \
    --n "$n" --seed 1729 --output "$output/inputs/$distribution.txt"
done

run "$python" -B - "$output" "${distributions[@]}" <<'PY'
import hashlib
import sys
from pathlib import Path

directory = Path(sys.argv[1])
with (directory / "inputs.sha256").open("x", encoding="ascii") as stream:
    for distribution in sys.argv[2:]:
        path = Path("inputs") / f"{distribution}.txt"
        stream.write(f"{hashlib.sha256((directory / path).read_bytes()).hexdigest()}  {path}\n")
PY

for distribution in "${distributions[@]}"; do
  input="$output/inputs/$distribution.txt"
  csv="$output/csv/$distribution"
  # One native run measures both process counts and shares the sequential baseline.
  run "$python" -B -m benchmarks.runner --input "$input" --sizes "$n" \
    --workload integration --processes 1 2 --block-size 128 \
    "${physics[@]}" --output "$csv-python.csv"
  for workers in 1 2; do
    # mpi_runner uses count for Leapfrog and exposes no partition-mode option.
    run "$launcher" -n "$workers" "$python" -B -m benchmarks.mpi_runner \
      --input "$input" --sizes "$n" --workload integration --warmups 0 \
      "${physics[@]}" --raw-output "$csv-mpi-p$workers-raw.csv" \
      --summary-output "$csv-mpi-p$workers-summary.csv"
    run env OMP_THREAD_LIMIT=2 ./build/bh_benchmark --input "$input" --n "$n" \
      --variant openmp --threads "$workers" --schedule static "${physics[@]}" \
      --csv "$csv-openmp-p$workers.csv"
  done
done

run "$python" -B - "$output" "$n" "$repetitions" "${distributions[@]}" <<'PY'
import csv
import hashlib
import json
import math
import statistics
import sys
from pathlib import Path

directory = Path(sys.argv[1])
n, repetitions = map(int, sys.argv[2:4])
expected_repetitions = set(range(1, repetitions + 1))
checked = set()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def rows(name, source, count_field, time_field):
    path = directory / "csv" / f"{name}.csv"
    with path.open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    require(data, f"CSV vacío: {path}")
    for row in data:
        require(int(row[count_field]) == n and row["input_source"] == "file"
                and Path(row["input_path"]).resolve() == source.resolve() and not row["seed"],
                f"Procedencia incorrecta: {path}")
        for field, expected in (("G", 1), ("theta", 0.5), ("epsilon", 0.01),
                                ("dt", 0.00125), ("steps", 2)):
            require(float(row[field]) == expected, f"Parámetro incorrecto {field}: {path}")
        seconds = float(row[time_field])
        require(math.isfinite(seconds) and seconds >= 0, f"Tiempo inválido: {path}")
    checked.add(path)
    return data

hashes = {}
for line in (directory / "inputs.sha256").read_text(encoding="ascii").splitlines():
    digest, path = line.split("  ", 1)
    require(hashlib.sha256((directory / path).read_bytes()).hexdigest() == digest,
            f"El archivo de entrada cambió: {path}")
    hashes[path] = digest

configurations = []
for distribution in sys.argv[4:]:
    source = directory / "inputs" / f"{distribution}.txt"
    require(str(source.relative_to(directory)) in hashes, f"Falta el hash: {source}")
    python_rows = rows(f"{distribution}-python", source, "particle_count",
                       "integration_total_median_seconds")
    python_keys = {(row["implementation"], int(row["processes"])) for row in python_rows}
    require(len(python_rows) == 3 and python_keys == {
        ("sequential", 1), ("multiprocessing", 1), ("multiprocessing", 2),
    }, f"Configuraciones Python incompletas: {distribution}")
    for row in python_rows:
        require(row["workload"] == "integration" and int(row["repetitions"]) == repetitions,
                f"Carga o repeticiones Python incorrectas: {distribution}")
        if row["implementation"] == "multiprocessing":
            require(int(row["block_size"]) == 128, f"Bloque incorrecto: {distribution}")
    configurations.extend((distribution, backend, workers) for backend, workers in sorted(python_keys))
    for workers in (1, 2):
        prefix = f"{distribution}-mpi-p{workers}"
        summary = rows(f"{prefix}-summary", source, "N", "median_max_seconds")
        raw = rows(f"{prefix}-raw", source, "N", "rank_seconds")
        require(len(summary) == 1 and int(summary[0]["repetitions"]) == repetitions
                and int(summary[0]["warmups"]) == 0, f"Resumen incorrecto: {prefix}")
        require(all(row["workload"] == "integration" and int(row["processes"]) == workers
                    for row in summary + raw), f"Configuración incorrecta: {prefix}")
        keys = {(int(row["repetition"]), int(row["rank"])) for row in raw}
        require(len(raw) == len(keys) == workers * repetitions and keys == {
            (rep, rank) for rep in expected_repetitions for rank in range(workers)
        }, f"Repeticiones o ranks incorrectos: {prefix}")
        maxima = []
        for rep in sorted(expected_repetitions):
            group = [row for row in raw if int(row["repetition"]) == rep]
            maximum = max(float(row["rank_seconds"]) for row in group)
            require(all(float(row["max_seconds"]) == maximum
                        and int(row["validated_global_id_count"]) == n for row in group)
                    and sum(int(row["local_particle_count"]) for row in group) == n,
                    f"Tiempo máximo o conteo incorrecto: {prefix}, repetición {rep}")
            maxima.append(maximum)
        require(float(summary[0]["median_max_seconds"]) == statistics.median(maxima),
                f"Mediana incorrecta: {prefix}")
        configurations.append((distribution, "mpi", workers))

        prefix = f"{distribution}-openmp-p{workers}"
        data = rows(prefix, source, "N", "integration_seconds")
        require(len(data) == repetitions and {int(row["repetition"]) for row in data}
                == expected_repetitions, f"Repeticiones incorrectas: {prefix}")
        require(all(row["variant"] == "openmp" and row["schedule"] == "static"
                    and int(row["threads_requested"]) == workers and row["status_code"] == "0"
                    and row["exit_code"] == "0" for row in data), f"Configuración incorrecta: {prefix}")
        configurations.append((distribution, "openmp", workers))

require(len(configurations) == len(set(configurations)) == 28, "Se requieren 28 configuraciones únicas.")
require(checked == set((directory / "csv").glob("*.csv")) and len(checked) == 28,
        "Cantidad inesperada de CSV nativos.")
report = {"configurations": configurations, "configuration_count": len(configurations),
          "repetitions_per_configuration": repetitions, "integration_runs": len(configurations) * repetitions,
          "native_csv_count": len(checked), "input_sha256": hashes}
with (directory / "verification.json").open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(f"Verificadas {len(configurations)} configuraciones y {report['integration_runs']} integraciones.")
PY

archive="$output.zip"
record "$python" -B - "$output" "$archive"
if ! "$python" -B - "$output" "$archive" <<'PY'
import sys
import zipfile
from pathlib import Path

directory, archive = map(Path, sys.argv[1:])
files = sorted(path for path in directory.rglob("*") if path.is_file())
with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as bundle:
    for path in files:
        bundle.write(path, path.relative_to(directory.parent))
with zipfile.ZipFile(archive) as bundle:
    if bundle.testzip() is not None or len(bundle.namelist()) != len(files):
        raise ValueError(f"ZIP incompleto: {archive}")
PY
then
  printf 'ERROR al crear o verificar el ZIP: %s\n' "$archive" | tee -a "$log" >&2
  exit 1
fi
printf 'Resultado verificado: %s\nZIP: %s\n' "$output" "$archive"
