"""Intercambio de registros LET compactos mediante ``MPI.Alltoallv``.

Cada registro ocupa 88 bytes en un formato de red fijo: etiqueta de 1 byte,
7 bytes reservados, dos enteros con signo de 64 bits y ocho ``float64``. Los
enteros son ``owner_rank`` y ``global_id`` (o -1 para un agregado). Para
partículas, los cuatro últimos flotantes reservados deben ser cero. Conteos y
desplazamientos de ``Alltoallv`` se expresan en bytes, pues el tipo MPI es
``MPI.BYTE``.

Los mensajes no contienen nodos del octree ni usan pickle. El control de
errores local se acuerda entre rangos antes de iniciar las colectivas de
conteo y datos, de modo que un rango no avance a ``Alltoallv`` si otro no pudo
validar sus registros.
"""

from array import array
import struct

from mpi4py import MPI

from mpi.let import AggregateNodeRecord, LETRecord, LETRecordKind, ParticleRecord


_RECORD = struct.Struct(">B7xqq8d")
LET_RECORD_SIZE = _RECORD.size
_MAX_MPI_COUNT = (1 << 31) - 1
_MAX_INT64 = (1 << 63) - 1


def _pack_records(records, process_count):
    """Empaqueta una secuencia de registros LET en registros binarios fijos."""
    payload = bytearray()
    for record in records:
        if isinstance(record, AggregateNodeRecord):
            if record.owner_rank > _MAX_INT64:
                raise OverflowError("owner_rank no cabe en un entero con signo de 64 bits.")
            if not 0 <= record.owner_rank < process_count:
                raise ValueError("owner_rank debe ser un rango MPI válido.")
            payload.extend(_RECORD.pack(
                int(LETRecordKind.AGGREGATE_NODE),
                record.owner_rank,
                -1,
                *record.center,
                record.size,
                record.mass,
                *record.center_of_mass,
            ))
        elif isinstance(record, ParticleRecord):
            if record.owner_rank > _MAX_INT64 or record.global_id > _MAX_INT64:
                raise OverflowError("owner_rank y global_id deben caber en enteros con signo de 64 bits.")
            if not 0 <= record.owner_rank < process_count:
                raise ValueError("owner_rank debe ser un rango MPI válido.")
            payload.extend(_RECORD.pack(
                int(LETRecordKind.PARTICLE),
                record.owner_rank,
                record.global_id,
                *record.position,
                record.mass,
                0.0,
                0.0,
                0.0,
                0.0,
            ))
        else:
            raise TypeError("Cada elemento debe ser AggregateNodeRecord o ParticleRecord.")
    return bytes(payload)


def _unpack_records(payload, process_count=None):
    """Valida y reconstruye los registros de un único bloque recibido."""
    try:
        view = memoryview(payload).cast("B")
    except (TypeError, ValueError) as error:
        raise TypeError("El bloque LET debe ser un buffer contiguo de bytes.") from error
    if len(view) % LET_RECORD_SIZE:
        raise ValueError("El tamaño del bloque LET no es múltiplo del registro fijo.")

    records = []
    for offset in range(0, len(view), LET_RECORD_SIZE):
        if any(view[offset + 1:offset + 8]):
            raise ValueError("Los siete bytes de padding LET deben ser cero.")
        tag, owner_rank, global_id, *values = _RECORD.unpack_from(view, offset)
        if process_count is not None and not 0 <= owner_rank < process_count:
            raise ValueError("owner_rank recibido no es un rango MPI válido.")
        try:
            kind = LETRecordKind(tag)
        except ValueError as error:
            raise ValueError(f"Etiqueta LET desconocida: {tag}.") from error

        if kind is LETRecordKind.AGGREGATE_NODE:
            if global_id != -1:
                raise ValueError("Un agregado debe usar -1 en el campo reservado global_id.")
            records.append(AggregateNodeRecord(
                center=tuple(values[0:3]),
                size=values[3],
                mass=values[4],
                center_of_mass=tuple(values[5:8]),
                owner_rank=owner_rank,
            ))
        elif kind is LETRecordKind.PARTICLE:
            if any(value != 0.0 for value in values[4:8]):
                raise ValueError("Los campos flotantes reservados de una partícula deben ser cero.")
            records.append(ParticleRecord(
                global_id=global_id,
                position=tuple(values[0:3]),
                mass=values[3],
                owner_rank=owner_rank,
            ))
        else:  # pragma: no cover - IntEnum limita los casos posibles.
            raise ValueError(f"Tipo LET no soportado: {kind}.")
    return tuple(records)


def _raise_coordinated_preparation_error(comm, error):
    """Hace que todos los rangos fallen igual si alguno no pudo preparar datos."""
    local_error = None if error is None else (type(error).__name__, str(error))
    gathered_errors = comm.allgather(local_error)
    first_error = next(
        ((source, item) for source, item in enumerate(gathered_errors) if item is not None),
        None,
    )
    if first_error is None:
        return

    source, (error_name, message) = first_error
    error_type = {
        "TypeError": TypeError,
        "ValueError": ValueError,
        "OverflowError": OverflowError,
    }.get(error_name, RuntimeError)
    raise error_type(f"Preparación LET inválida en rango {source} ({error_name}): {message}")


def exchange_let_records(comm, records_by_receiver, diagnostics=None) -> tuple[LETRecord, ...]:
    """Intercambia los LET de cada destino y devuelve los registros recibidos.

    ``records_by_receiver[d]`` es una secuencia determinista de registros para
    el rango ``d``. El resultado concatena los bloques recibidos por rango
    emisor ascendente, manteniendo el orden original de cada bloque. ``owner_rank``
    identifica al propietario lógico contenido en el registro, no se sobrescribe.
    Todos los rangos del comunicador deben invocar la función en el mismo orden.
    """
    process_count = comm.Get_size()
    rank = comm.Get_rank()
    send_blocks = None
    local_error = None

    pack_started = MPI.Wtime() if diagnostics is not None else None
    try:
        if isinstance(records_by_receiver, (str, bytes)):
            raise TypeError("records_by_receiver debe tener una secuencia por rango destino.")
        if len(records_by_receiver) != process_count:
            raise ValueError("Debe haber exactamente una secuencia LET por rango destino.")
        send_blocks = tuple(
            _pack_records(records_by_receiver[d], process_count)
            for d in range(process_count)
        )
        send_record_counts = tuple(len(block) // LET_RECORD_SIZE for block in send_blocks)
        send_byte_counts = tuple(len(block) for block in send_blocks)
        if any(count > _MAX_MPI_COUNT for count in send_byte_counts):
            raise OverflowError("Un bloque LET supera el máximo de conteo de MPI.Alltoallv.")
        if sum(send_byte_counts) > _MAX_MPI_COUNT:
            raise OverflowError("El buffer LET total supera el máximo de desplazamiento de MPI.Alltoallv.")
        send_buffer = b"".join(send_blocks)
    except Exception as error:
        local_error = error
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["let_pack"] += MPI.Wtime() - pack_started

    control_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _raise_coordinated_preparation_error(comm, local_error)
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - control_started

    if diagnostics is not None:
        diagnostics.add("bytes_sent", sum(send_byte_counts))

    # El intercambio de cantidades usa enteros de 64 bits explícitos; Alltoallv
    # recibe conteos y desplazamientos en bytes al operar sobre MPI.BYTE.
    send_counts = array("q", send_record_counts)
    receive_counts = array("q", [0] * process_count)
    if send_counts.itemsize != 8 or receive_counts.itemsize != 8:
        raise RuntimeError("array('q') debe tener elementos de 64 bits para MPI.LONG_LONG.")
    exchange_started = MPI.Wtime() if diagnostics is not None else None
    comm.Alltoall(
        [send_counts, MPI.LONG_LONG],
        [receive_counts, MPI.LONG_LONG],
    )
    if diagnostics is not None:
        diagnostics.phase_seconds["mpi_exchange"] += MPI.Wtime() - exchange_started
        exchange_started = MPI.Wtime()

    receive_error = None
    buffer_started = MPI.Wtime() if diagnostics is not None else None
    try:
        receive_byte_counts = [count * LET_RECORD_SIZE for count in receive_counts]
        if any(count < 0 or count > _MAX_MPI_COUNT for count in receive_byte_counts):
            raise OverflowError(
                "Un bloque LET recibido supera el máximo de conteo de MPI.Alltoallv."
            )
        if sum(receive_byte_counts) > _MAX_MPI_COUNT:
            raise OverflowError(
                "El buffer LET recibido supera el máximo de desplazamiento de MPI.Alltoallv."
            )

        send_byte_displacements = []
        receive_byte_displacements = []
        send_offset = 0
        receive_offset = 0
        for count in send_byte_counts:
            send_byte_displacements.append(send_offset)
            send_offset += count
        for count in receive_byte_counts:
            receive_byte_displacements.append(receive_offset)
            receive_offset += count
        receive_buffer = bytearray(receive_offset)
    except Exception as error:
        receive_error = error
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_buffer_preparation"] += MPI.Wtime() - buffer_started
    control_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _raise_coordinated_preparation_error(comm, receive_error)
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - control_started

    comm.Alltoallv(
        [send_buffer, send_byte_counts, send_byte_displacements, MPI.BYTE],
        [receive_buffer, receive_byte_counts, receive_byte_displacements, MPI.BYTE],
    )
    if diagnostics is not None:
        diagnostics.phase_seconds["mpi_exchange"] += MPI.Wtime() - exchange_started
        diagnostics.add("bytes_received", len(receive_buffer))

    received = []
    unpack_started = MPI.Wtime() if diagnostics is not None else None
    try:
        for source in range(process_count):
            start = receive_byte_displacements[source]
            end = start + receive_byte_counts[source]
            received.extend(
                _unpack_records(
                    memoryview(receive_buffer)[start:end],
                    process_count=process_count,
                )
            )
    except Exception as error:
        # Aunque un emisor defectuoso puede hacer que solo un receptor detecte
        # el error, se sincroniza el resultado antes de retornar a la siguiente
        # fase colectiva del llamador.
        local_error = error
    else:
        local_error = None
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["let_reconstruction_validation"] += MPI.Wtime() - unpack_started
    control_started = MPI.Wtime() if diagnostics is not None else None
    try:
        _raise_coordinated_preparation_error(comm, local_error)
    finally:
        if diagnostics is not None:
            diagnostics.phase_seconds["mpi_error_coordination"] += MPI.Wtime() - control_started
    if diagnostics is not None:
        diagnostics.set("let_records_sent", sum(send_record_counts))
        diagnostics.set(
            "aggregate_records_sent",
            sum(isinstance(record, AggregateNodeRecord)
                for destination in records_by_receiver for record in destination),
        )
        diagnostics.set(
            "particle_records_sent",
            sum(isinstance(record, ParticleRecord)
                for destination in records_by_receiver for record in destination),
        )
        diagnostics.set("let_records_received", len(received))
        diagnostics.set(
            "aggregate_records_received",
            sum(isinstance(record, AggregateNodeRecord) for record in received),
        )
        diagnostics.set(
            "particle_records_received",
            sum(isinstance(record, ParticleRecord) for record in received),
        )
    return tuple(received)
