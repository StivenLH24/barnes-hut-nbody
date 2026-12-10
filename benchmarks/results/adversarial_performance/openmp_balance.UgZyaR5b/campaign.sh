#!/usr/bin/env bash
set -euo pipefail

mode=full
n=1024
repetitions=3
case "${1:-}" in
  "") ;;
  --smoke) mode=smoke; n=16; repetitions=1 ;;
  *) printf 'Uso: bash %s [--smoke]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Uso: bash %s [--smoke]\n' "$0" >&2
  exit 2
fi

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
cd "$script_dir/.."
python="${PYTHON:-python3}"
compiler="${BH_CC:-gcc-16}"
base=benchmarks/results/adversarial_performance
pilot="$base/pilot.worPy6SC"
mkdir -p "$base"
output="$(mktemp -d "$base/openmp_balance.XXXXXXXX")"
log="$output/campaign.log"
commands="$output/commands.sh"
printf 'Resultados: %s\n' "$output"
printf '# Invocaciones desde la raíz. campaign.sh contiene los bloques Python y la lógica de la campaña.\n' > "$commands"

record() {
  printf '%q ' "$@" >> "$commands"
  printf '\n' >> "$commands"
}

run() {
  local code
  record "$@"
  printf '%q ' "$@" >> "$log"
  printf '\n' >> "$log"
  if "$@" >> "$log" 2>&1; then
    printf 'OK\n' >> "$log"
  else
    code=$?
    printf 'ERROR (%s): %s. Consulta %s\n' "$code" "$*" "$log" | tee -a "$log" >&2
    exit "$code"
  fi
}

run cp "$script_dir/run_openmp_balance.sh" "$output/campaign.sh"
run mkdir "$output/inputs" "$output/csv"
distributions=(uniform colliding_clusters concentrated asymmetric)
policies=(static dynamic guided)

run "$python" -B - "$output" "$mode" "$n" "$repetitions" "$compiler" "$pilot" <<'PY'
import json
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

directory, mode, n, repetitions, compiler, pilot = sys.argv[1:]

def command(*args):
    return subprocess.check_output(args, text=True, stderr=subprocess.STDOUT).strip()

physical_cores = None
if sys.platform == "darwin":
    try:
        physical_cores = int(command("sysctl", "-n", "hw.physicalcpu"))
    except (OSError, subprocess.CalledProcessError, ValueError) as error:
        print(f"No se pudo consultar el número de núcleos físicos: {error}", file=sys.stderr)

environment = {
    "mode": mode, "N": int(n), "repetitions": int(repetitions), "seed": 1729,
    "input_origin": "smoke generator" if mode == "smoke" else f"{pilot}/inputs",
    "parameters": {"G": 1, "theta": 0.5, "epsilon": 0.01, "dt": 0.00125, "steps": 2,
                   "threads_requested": 2, "policies": ["static", "dynamic", "guided"]},
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "python_executable": sys.executable, "python_version": sys.version,
    "gcc_executable": compiler, "gcc_version": command(compiler, "--version"),
    "system": platform.platform(), "architecture": platform.machine(),
    "logical_cores": os.cpu_count(),
    "physical_cores": physical_cores,
    "openmp_environment": {"OMP_THREAD_LIMIT": "2"},
    "git_commit": command("git", "rev-parse", "HEAD"),
    "git_status": command("git", "status", "--short"),
}
with (Path(directory) / "environment.json").open("x", encoding="utf-8") as stream:
    json.dump(environment, stream, indent=2)
    stream.write("\n")
PY

for distribution in "${distributions[@]}"; do
  input="$output/inputs/$distribution.txt"
  if [[ "$mode" == smoke ]]; then
    run "$python" -B -m python.sequential.distributions --distribution "$distribution" \
      --n "$n" --seed 1729 --output "$input"
  else
    run cp "$pilot/inputs/$distribution.txt" "$input"
  fi
done

run "$python" -B - "$output" "$mode" "$pilot" "${distributions[@]}" <<'PY'
import hashlib
import sys
from pathlib import Path

directory, mode, pilot, *distributions = sys.argv[1:]
directory, pilot = Path(directory), Path(pilot)
original = {}
if mode == "full":
    for line in (pilot / "inputs.sha256").read_text(encoding="ascii").splitlines():
        digest, name = line.split("  ", 1)
        original[name] = digest
with (directory / "inputs.sha256").open("x", encoding="ascii") as stream:
    for distribution in distributions:
        name = f"inputs/{distribution}.txt"
        digest = hashlib.sha256((directory / name).read_bytes()).hexdigest()
        if mode == "full" and digest != original.get(name):
            raise ValueError(f"SHA-256 distinto del piloto: {name}")
        stream.write(f"{digest}  {name}\n")
PY

run make -B -C c "CC=$compiler" ../build/bh_benchmark

progress=0
for distribution in "${distributions[@]}"; do
  for policy in "${policies[@]}"; do
    progress=$((progress + 1))
    printf '[%d/12] %s · %s\n' "$progress" "$distribution" "$policy" | tee -a "$log"
    prefix="$output/csv/$distribution-$policy"
    run env OMP_THREAD_LIMIT=2 ./build/bh_benchmark \
      --input "$output/inputs/$distribution.txt" --n "$n" --variant openmp \
      --threads 2 --schedule "$policy" --repetitions "$repetitions" \
      --G 1 --theta 0.5 --epsilon 0.01 --dt 0.00125 --steps 2 \
      --csv "$prefix-global.csv" --thread-output "$prefix-threads.csv"
  done
done

run "$python" -B - "$output" "$n" "$repetitions" "${distributions[@]}" <<'PY'
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

directory = Path(sys.argv[1])
n, repetitions = map(int, sys.argv[2:4])
rep_ids = set(range(1, repetitions + 1))
phases = {("benchmark_initial", 0), ("integration", 0), ("integration", 1), ("integration", 2)}
files = set()
configuration_count = integration_count = evaluation_count = thread_rows = 0
reduced_teams = []

def require(condition, message):
    if not condition:
        raise ValueError(message)

def read_rows(path, source, policy, metric):
    with path.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    require(rows, f"CSV vacío: {path}")
    for row in rows:
        require(row["N"] == str(n) and row["threads_requested"] == "2"
                and row["schedule"] == policy and row["input_source"] == "file"
                and Path(row["input_path"]).resolve() == source.resolve() and not row["seed"],
                f"Configuración o procedencia incorrecta: {path}")
        require(all(float(row[field]) == expected for field, expected in
                    (("G", 1), ("theta", .5), ("epsilon", .01), ("dt", .00125), ("steps", 2))),
                f"Parámetros físicos incorrectos: {path}")
        seconds = float(row[metric])
        require(math.isfinite(seconds) and seconds >= 0, f"Tiempo inválido: {path}")
    files.add(path)
    return rows

for line in (directory / "inputs.sha256").read_text(encoding="ascii").splitlines():
    digest, name = line.split("  ", 1)
    require(hashlib.sha256((directory / name).read_bytes()).hexdigest() == digest,
            f"El archivo de entrada cambió: {name}")

for distribution in sys.argv[4:]:
    source = directory / "inputs" / f"{distribution}.txt"
    for policy in ("static", "dynamic", "guided"):
        prefix = directory / "csv" / f"{distribution}-{policy}"
        global_rows = read_rows(Path(f"{prefix}-global.csv"), source, policy, "integration_seconds")
        threads = read_rows(Path(f"{prefix}-threads.csv"), source, policy, "work_seconds")
        by_rep = {int(row["repetition"]): row for row in global_rows}
        require(len(global_rows) == repetitions and set(by_rep) == rep_ids and
                all(row["variant"] == "openmp" and row["status_code"] == "0" and row["exit_code"] == "0"
                    for row in global_rows), f"Integraciones inválidas: {prefix}")
        groups = defaultdict(list)
        for row in threads:
            groups[int(row["repetition"]), row["phase"], int(row["evaluation"])].append(row)
        require(set(groups) == {(rep, phase, step) for rep in rep_ids for phase, step in phases},
                f"Evaluaciones incompletas: {prefix}")
        for (rep, phase, step), rows in sorted(groups.items()):
            team = int(rows[0]["threads_effective"])
            targets = [int(row["targets"]) for row in rows]
            require(1 <= team <= 2 and all(int(row["threads_effective"]) == team for row in rows)
                    and sorted(int(row["thread_id"]) for row in rows) == list(range(team))
                    and all(target >= 0 for target in targets) and sum(targets) == n,
                    f"Equipo u objetivos inválidos: {prefix}, {rep}/{phase}/{step}")
            if phase == "benchmark_initial":
                require(int(by_rep[rep]["threads_used"]) == team, f"Equipo inicial inconsistente: {prefix}")
            if team < 2:
                reduced_teams.append({"distribution": distribution, "policy": policy,
                                      "repetition": rep, "phase": phase, "evaluation": step, "threads": team})
        configuration_count += 1
        integration_count += len(global_rows)
        evaluation_count += len(groups)
        thread_rows += len(threads)

require((configuration_count, integration_count, evaluation_count) == (12, 12 * repetitions, 48 * repetitions),
        "Cobertura de campaña incorrecta.")
require(files == set((directory / "csv").glob("*.csv")) and len(files) == 24, "Se requieren 24 CSV.")
expected_thread_rows = 2 * evaluation_count
require(thread_rows == expected_thread_rows - len(reduced_teams), "Cantidad de filas por hilo inconsistente.")
report = {"configurations": configuration_count, "integrations": integration_count, "native_csv": len(files),
          "instrumented_evaluations": evaluation_count, "thread_rows": thread_rows,
          "expected_rows_with_two_threads": expected_thread_rows, "reduced_teams": reduced_teams}
with (directory / "verification.json").open("x", encoding="utf-8") as stream:
    json.dump(report, stream, indent=2)
    stream.write("\n")
print(json.dumps(report))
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
printf 'Resultados verificados: %s\nZIP: %s\n' "$output" "$archive"
