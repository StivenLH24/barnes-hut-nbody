"""Ordenamiento Morton y distribución inicial de partículas con mpi4py.

El proceso raíz conserva el conjunto de entrada. Tras ordenar, cada proceso
recibe solo su bloque contiguo mediante ``Comm.scatter``.
"""

from dataclasses import dataclass
import math
from numbers import Real


MORTON_BITS = 21


@dataclass(frozen=True)
class ParticleBlock:
    """Partículas locales en orden Morton y sus índices en el conjunto original."""

    indices: tuple
    positions: tuple
    velocities: tuple
    masses: tuple
    keys: tuple
    global_count: int
    bounds: tuple
    counts: tuple
    partition_metrics: tuple = ()


def _finite_number(value, name):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{name} debe ser un número real.")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} debe ser finito.")
    return value


def _validated_positions(positions):
    result = []
    for index, position in enumerate(positions):
        if len(position) != 3:
            raise ValueError(f"La posición {index} debe tener tres coordenadas.")
        result.append(tuple(
            _finite_number(value, f"Coordenada {axis} de la posición {index}")
            for axis, value in enumerate(position)
        ))
    return tuple(result)


def global_bounds(positions):
    """Devuelve límites globales ``((xmin,ymin,zmin),(xmax,ymax,zmax))``."""
    positions = _validated_positions(positions)
    if not positions:
        return ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    return (
        tuple(min(position[axis] for position in positions) for axis in range(3)),
        tuple(max(position[axis] for position in positions) for axis in range(3)),
    )


def _spread_bits(value):
    """Intercala dos ceros entre los bits de un entero de 21 bits."""
    result = 0
    for bit in range(MORTON_BITS):
        result |= ((value >> bit) & 1) << (3 * bit)
    return result


def morton_key(position, bounds, bits=MORTON_BITS):
    """Calcula una clave Morton 3D normalizada en la caja global común.

    Las coordenadas se cuantizan a ``bits`` por eje. Los ejes sin extensión
    reciben coordenada cero; los extremos se incluyen y quedan dentro del rango.
    Aquí se mantiene una caja rectangular por eje; la definición de la caja
    cúbica común se decidirá durante la construcción del octree distribuido.
    """
    if isinstance(bits, bool) or not isinstance(bits, int) or not 1 <= bits <= MORTON_BITS:
        raise ValueError(f"bits debe estar entre 1 y {MORTON_BITS}.")
    if len(position) != 3 or len(bounds) != 2 or any(len(side) != 3 for side in bounds):
        raise ValueError("position y bounds deben describir tres dimensiones.")
    point = tuple(_finite_number(value, "Coordenada") for value in position)
    lower = tuple(_finite_number(value, "Límite inferior") for value in bounds[0])
    upper = tuple(_finite_number(value, "Límite superior") for value in bounds[1])
    limit = (1 << bits) - 1
    coordinates = []
    for axis in range(3):
        if lower[axis] > upper[axis]:
            raise ValueError("Los límites inferiores no pueden superar los superiores.")
        if point[axis] < lower[axis] or point[axis] > upper[axis]:
            raise ValueError("La posición debe estar dentro de la caja global.")
        span = upper[axis] - lower[axis]
        coordinate = 0 if span == 0.0 else int((point[axis] - lower[axis]) / span * limit)
        coordinates.append(min(limit, max(0, coordinate)))
    return (
        _spread_bits(coordinates[0])
        | (_spread_bits(coordinates[1]) << 1)
        | (_spread_bits(coordinates[2]) << 2)
    )


def partition_counts(particle_count, process_count):
    """Reparte rangos contiguos equilibrados; los primeros reciben el residuo."""
    if isinstance(particle_count, bool) or not isinstance(particle_count, int) or particle_count < 0:
        raise ValueError("particle_count debe ser un entero no negativo.")
    if isinstance(process_count, bool) or not isinstance(process_count, int) or process_count <= 0:
        raise ValueError("process_count debe ser un entero positivo.")
    quotient, remainder = divmod(particle_count, process_count)
    return tuple(quotient + (rank < remainder) for rank in range(process_count))


def order_particles(positions, velocities, masses):
    """Ordena determinísticamente por (clave Morton, índice original)."""
    positions = _validated_positions(positions)
    count = len(positions)
    if len(velocities) != count or len(masses) != count:
        raise ValueError("positions, velocities y masses deben tener igual longitud.")
    checked_velocities = []
    checked_masses = []
    for index, velocity in enumerate(velocities):
        if len(velocity) != 3:
            raise ValueError(f"La velocidad {index} debe tener tres componentes.")
        checked_velocities.append(tuple(
            _finite_number(value, f"Componente {axis} de la velocidad {index}")
            for axis, value in enumerate(velocity)
        ))
    for index, mass in enumerate(masses):
        mass = _finite_number(mass, f"Masa {index}")
        if mass < 0:
            raise ValueError("Las masas no pueden ser negativas.")
        checked_masses.append(mass)

    bounds = global_bounds(positions)
    keys = tuple(morton_key(position, bounds) for position in positions)
    order = sorted(range(count), key=lambda index: (keys[index], index))
    return {
        "bounds": bounds,
        "indices": tuple(order),
        "positions": tuple(positions[index] for index in order),
        "velocities": tuple(checked_velocities[index] for index in order),
        "masses": tuple(checked_masses[index] for index in order),
        "keys": tuple(keys[index] for index in order),
    }


def distribute_particles(comm, positions=None, velocities=None, masses=None, root=0):
    """Ordena en root y dispersa bloques; los demás procesos pasan None.

    Las posiciones, velocidades y masas de entrada solo se requieren en ``root``.
    No se hace broadcast ni allgather del conjunto global de partículas.
    """
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    if isinstance(root, bool) or not isinstance(root, int) or not 0 <= root < process_count:
        raise ValueError("root debe ser un rango MPI válido.")

    metadata = None
    chunks = None
    root_error = None
    if rank == root:
        try:
            ordered = order_particles(positions, velocities, masses)
            count = len(ordered["indices"])
            counts = partition_counts(count, process_count)
            chunks = []
            offset = 0
            for local_count in counts:
                end = offset + local_count
                chunks.append({
                    name: ordered[name][offset:end]
                    for name in ("indices", "positions", "velocities", "masses", "keys")
                })
                offset = end
            metadata = (count, ordered["bounds"], counts)
        except Exception as error:
            root_error = (type(error).__name__, str(error))

    root_error = comm.bcast(root_error, root=root)
    if root_error is not None:
        error_name, message = root_error
        error_type = {
            "TypeError": TypeError,
            "ValueError": ValueError,
            "OverflowError": OverflowError,
        }.get(error_name, RuntimeError)
        raise error_type(f"Error en datos/preparación del proceso raíz ({error_name}): {message}")

    count, bounds, counts = comm.bcast(metadata, root=root)
    local = comm.scatter(chunks if rank == root else None, root=root)
    if rank == root:
        # scatter ya serializó y entregó los bloques; liberar las copias temporales.
        del chunks
        del ordered
    return ParticleBlock(
        indices=tuple(local["indices"]),
        positions=tuple(local["positions"]),
        velocities=tuple(local["velocities"]),
        masses=tuple(local["masses"]),
        keys=tuple(local["keys"]),
        global_count=count,
        bounds=bounds,
        counts=tuple(counts),
    )


def gather_particles(comm, block, root=0):
    """Reconstruye en root el estado global indexado originalmente; otros retornan None.

    Las inconsistencias locales se coordinan antes de ``gather`` para que ningún
    rango entre en una colectiva mientras otro falla durante la validación.
    """
    rank = comm.Get_rank()
    process_count = comm.Get_size()
    if isinstance(root, bool) or not isinstance(root, int) or not 0 <= root < process_count:
        raise ValueError("root debe ser un rango MPI válido.")

    local_error = None
    try:
        fields = (block.indices, block.positions, block.velocities, block.masses)
        lengths = tuple(len(values) for values in fields)
        if len(set(lengths)) != 1:
            raise ValueError("indices, positions, velocities y masses deben tener igual longitud.")
        if isinstance(block.global_count, bool) or not isinstance(block.global_count, int) or block.global_count < 0:
            raise ValueError("global_count debe ser un entero no negativo.")
        local_indices = tuple(block.indices)
        if any(isinstance(index, bool) or not isinstance(index, int) for index in local_indices):
            raise TypeError("Cada índice local debe ser un entero.")
        if len(set(local_indices)) != len(local_indices):
            raise ValueError("Los índices locales deben ser únicos.")
        if any(index < 0 or index >= block.global_count for index in local_indices):
            raise ValueError("Un índice local está fuera del rango global.")
        local_records = tuple(
            (index, position, velocity, mass)
            for index, position, velocity, mass in zip(
                block.indices, block.positions, block.velocities, block.masses
            )
        )
    except (AttributeError, TypeError, ValueError) as error:
        local_error = (type(error).__name__, str(error))

    local_count = getattr(block, "global_count", None)
    gathered_validation = comm.allgather((local_error, local_count))
    errors = [entry[0] for entry in gathered_validation]
    first_error = next((error for error in errors if error is not None), None)
    if first_error is not None:
        error_name, message = first_error
        error_type = TypeError if error_name == "TypeError" else ValueError
        raise error_type(f"Bloque local inválido en MPI: {error_name}: {message}")
    if len({entry[1] for entry in gathered_validation}) != 1:
        raise ValueError("Todos los bloques MPI deben declarar el mismo global_count.")

    gathered = comm.gather(local_records, root=root)
    result = None
    result_error = None
    if rank == root:
        records = [record for rank_records in gathered for record in rank_records]
        if len(records) != block.global_count:
            result_error = "La reunión MPI perdió o duplicó partículas."
        else:
            records.sort(key=lambda record: record[0])
            indices = [record[0] for record in records]
            if indices != list(range(block.global_count)):
                result_error = "Los índices globales reunidos no son una permutación completa."
            else:
                result = (
                    tuple(record[1] for record in records),
                    tuple(record[2] for record in records),
                    tuple(record[3] for record in records),
                )
    result_error = comm.bcast(result_error, root=root)
    if result_error is not None:
        raise RuntimeError(result_error)
    return result
