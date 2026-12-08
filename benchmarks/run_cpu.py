"""Ejecuta Leapfrog con un archivo de siete columnas en un backend CPU."""

import argparse
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
BUILD_COMMAND = "make -C c ../build/bh_benchmark"


def _positive_int(value):
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("debe ser un entero positivo")
    return parsed


def _parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("sequential", "multiprocessing", "mpi", "openmp"),
                        required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--workers", type=_positive_int, default=1)
    parser.add_argument("--theta", type=float, required=True)
    parser.add_argument("--epsilon", type=float, required=True)
    parser.add_argument("--g", type=float, required=True)
    parser.add_argument("--dt", type=float, required=True)
    parser.add_argument("--steps", type=_positive_int, required=True)
    parser.add_argument("--repetitions", type=_positive_int, default=1)
    parser.add_argument("--output", type=Path, required=True,
                        help="CSV nuevo. MPI también escribe un archivo con sufijo .raw.csv.")
    parser.add_argument("--dry-run", action="store_true", help="Muestra el comando sin ejecutarlo.")
    args = parser.parse_args(argv)
    if args.backend == "sequential" and args.workers != 1:
        parser.error("--backend sequential requiere --workers 1.")
    if not math.isfinite(args.theta) or args.theta < 0:
        parser.error("--theta debe ser finito y no negativo.")
    for name in ("epsilon", "g", "dt"):
        value = getattr(args, name)
        if not math.isfinite(value) or value <= 0:
            parser.error(f"--{name} debe ser finito y positivo.")
    if args.backend == "mpi" and any(
        key in os.environ for key in ("OMPI_COMM_WORLD_SIZE", "PMI_SIZE", "PMIX_RANK", "MPI_LOCALRANKID")
    ):
        parser.error("Ejecuta el orquestador directamente para evitar lanzamientos MPI anidados.")
    args.input = args.input.absolute()
    args.output = args.output.absolute()
    if not args.input.is_file():
        parser.error(f"--input no es un archivo existente: {args.input}")
    return parser, args


def _raw_path(output):
    return output.with_name(f"{output.stem}.raw.csv")


def _program(executable, *, check, description):
    # Preserve a virtualenv symlink so Python can find its pyvenv.cfg.
    if os.path.dirname(executable):
        executable = os.path.abspath(executable)
    if not check:
        return executable
    found = shutil.which(executable)
    if found is None:
        raise FileNotFoundError(f"{description} no disponible: {executable}")
    return os.path.abspath(found)


def _native_command(args):
    common = [
        "--input", str(args.input), "--theta", str(args.theta), "--epsilon", str(args.epsilon),
        "--G", str(args.g), "--dt", str(args.dt), "--steps", str(args.steps),
        "--repetitions", str(args.repetitions),
    ]
    workers = str(args.workers)
    check = not args.dry_run
    if args.backend == "openmp":
        binary = _program(
            os.environ.get("BH_BENCHMARK", str(ROOT / "build" / "bh_benchmark")),
            check=check, description=f"Ejecutable C/OpenMP (compila con {BUILD_COMMAND})",
        )
        return [binary, *common, "--threads", workers, "--variant", "openmp",
                "--csv", str(args.output)]
    if args.backend == "mpi":
        launcher = _program(os.environ.get("MPIEXEC", "mpirun"), check=check, description="Lanzador MPI")
        python = _program(os.environ.get("MPI_PYTHON", sys.executable), check=check,
                          description="Intérprete MPI_PYTHON")
        return [launcher, "-n", workers, python, "-B", "-m", "benchmarks.mpi_runner",
                "--workload", "integration", "--warmups", "0", *common,
                "--summary-output", str(args.output), "--raw-output", str(_raw_path(args.output))]
    python = _program(sys.executable, check=check, description="Intérprete Python")
    selection = ["--sequential-only"] if args.backend == "sequential" else ["--processes", workers]
    return [python, "-B", "-m", "benchmarks.runner", "--workload", "integration",
            *selection, *common, "--output", str(args.output)]


def _stop(process):
    if os.name != "posix":
        process.kill()
        process.wait()
        return

    def signal_group(signum):
        try:
            os.killpg(process.pid, signum)
        except ProcessLookupError:
            pass

    # The new session limits the signals to this invocation and its workers.
    signal_group(signal.SIGTERM)
    try:
        process.wait(timeout=5)
    except (subprocess.TimeoutExpired, KeyboardInterrupt):
        pass
    finally:
        signal_group(signal.SIGKILL)
        process.wait()


def _execute(command):
    process = subprocess.Popen(command, cwd=ROOT, start_new_session=os.name == "posix")
    try:
        code = process.wait()
    except KeyboardInterrupt:
        _stop(process)
        print("Ejecución interrumpida.", file=sys.stderr)
        return 130
    return code if code >= 0 else 128 - code


def main(argv=None):
    parser, args = _parse_args(argv)
    outputs = (args.output, _raw_path(args.output)) if args.backend == "mpi" else (args.output,)
    for output in outputs:
        if os.path.lexists(output):
            parser.error(f"La salida ya existe: {output}")
    try:
        command = _native_command(args)
        if args.dry_run:
            print(f"Dry-run ({args.backend}): {shlex.join(command)}")
            return 0
        return _execute(command)
    except OSError as error:
        parser.exit(2, f"{parser.prog}: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
