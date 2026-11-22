"""Pruebas unitarias y MPI del protocolo binario LET con ``Alltoallv``."""

import unittest
import struct

from mpi4py import MPI

from mpi.let import AggregateNodeRecord, LETRecordKind, ParticleRecord
from mpi.let_exchange import (
    LET_RECORD_SIZE,
    _RECORD,
    _pack_records,
    _unpack_records,
    exchange_let_records,
)


class LETBufferTests(unittest.TestCase):
    def test_round_trip_preserves_mixed_record_fields_exactly(self):
        records = (
            AggregateNodeRecord(
                center=(0.125, -2.5, 3.75),
                size=0.0625,
                mass=4.125,
                center_of_mass=(0.5, -1.25, 2.0),
                owner_rank=1,
            ),
            ParticleRecord(
                global_id=2**40 + 17,
                position=(1.125, -0.25, 99.5),
                mass=0.0,
                owner_rank=3,
            ),
        )
        payload = _pack_records(records, process_count=4)
        self.assertEqual(len(payload), 2 * LET_RECORD_SIZE)
        self.assertEqual(_unpack_records(payload), records)
        self.assertIsInstance(_unpack_records(payload)[0], AggregateNodeRecord)
        self.assertIsInstance(_unpack_records(payload)[1], ParticleRecord)

    def test_round_trip_preserves_non_dyadic_float64_values_exactly(self):
        records = (
            AggregateNodeRecord(
                center=(0.1, -0.2, 0.3),
                size=0.7,
                mass=1.1,
                center_of_mass=(-0.4, 0.6, -0.8),
                owner_rank=0,
            ),
            ParticleRecord(
                global_id=123456789,
                position=(0.1, 0.2, -0.3),
                mass=0.9,
                owner_rank=1,
            ),
        )
        rebuilt = _unpack_records(_pack_records(records, process_count=2))

        self.assertEqual(rebuilt, records)
        for before, after in zip(records, rebuilt):
            before_values = (
                before.center + (before.size, before.mass) + before.center_of_mass
                if isinstance(before, AggregateNodeRecord)
                else before.position + (before.mass,)
            )
            after_values = (
                after.center + (after.size, after.mass) + after.center_of_mass
                if isinstance(after, AggregateNodeRecord)
                else after.position + (after.mass,)
            )
            self.assertEqual(
                tuple(struct.pack(">d", value) for value in after_values),
                tuple(struct.pack(">d", value) for value in before_values),
            )

    def test_rejects_non_let_objects_and_invalid_owner_range(self):
        with self.assertRaisesRegex(TypeError, "AggregateNodeRecord o ParticleRecord"):
            _pack_records((object(),), process_count=2)
        with self.assertRaisesRegex(ValueError, "owner_rank"):
            _pack_records((ParticleRecord(1, (0, 0, 0), 1, 2),), process_count=2)

    def test_rejects_malformed_buffers_and_invalid_record_fields(self):
        with self.assertRaisesRegex(ValueError, "múltiplo"):
            _unpack_records(b"short")
        canonical = bytearray(_pack_records(
            (ParticleRecord(4, (0.1, 0.2, 0.3), 1.0, 0),), process_count=1
        ))
        canonical[1] = 1
        with self.assertRaisesRegex(ValueError, "padding LET deben ser cero"):
            _unpack_records(canonical, process_count=1)
        unknown_tag = _RECORD.pack(255, 0, -1, *([0.0] * 8))
        with self.assertRaisesRegex(ValueError, "Etiqueta LET desconocida"):
            _unpack_records(unknown_tag)
        bad_aggregate_sentinel = _RECORD.pack(
            int(LETRecordKind.AGGREGATE_NODE), 0, 4,
            0, 0, 0, 1, 1, 0, 0, 0,
        )
        with self.assertRaisesRegex(ValueError, "campo reservado"):
            _unpack_records(bad_aggregate_sentinel)
        bad_particle_reserved = _RECORD.pack(
            int(LETRecordKind.PARTICLE), 0, 4,
            0, 0, 0, 1, 0, 0, 0, 1,
        )
        with self.assertRaisesRegex(ValueError, "reservados"):
            _unpack_records(bad_particle_reserved)
        invalid_particle_mass = _RECORD.pack(
            int(LETRecordKind.PARTICLE), 0, 4,
            0, 0, 0, -1, 0, 0, 0, 0,
        )
        with self.assertRaisesRegex(ValueError, "no negativo"):
            _unpack_records(invalid_particle_mass)
        invalid_aggregate_mass = _RECORD.pack(
            int(LETRecordKind.AGGREGATE_NODE), 0, -1,
            0, 0, 0, 1, 0, 0, 0, 0,
        )
        with self.assertRaisesRegex(ValueError, "mayor que cero"):
            _unpack_records(invalid_aggregate_mass)
        invalid_owner = _RECORD.pack(
            int(LETRecordKind.PARTICLE), 4, 4,
            0, 0, 0, 1, 0, 0, 0, 0,
        )
        with self.assertRaisesRegex(ValueError, "owner_rank.*rango MPI"):
            _unpack_records(invalid_owner, process_count=4)


class LETAlltoallvTests(unittest.TestCase):
    def test_mixed_records_are_exchanged_with_exact_fields_and_types(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        destination = (rank + 1) % size
        records_by_receiver = [[] for _ in range(size)]
        records_by_receiver[destination] = [
            AggregateNodeRecord(
                center=(rank + 0.125, 2.25, -3.5),
                size=0.75,
                mass=5.125,
                center_of_mass=(rank + 0.5, 2.0, -3.0),
                owner_rank=rank,
            ),
            ParticleRecord(
                global_id=10**6 + rank,
                position=(rank + 0.25, -1.5, 7.75),
                mass=0.0,
                owner_rank=rank,
            ),
        ]

        received = exchange_let_records(comm, records_by_receiver)
        source = (rank - 1) % size
        expected = (
            AggregateNodeRecord(
                center=(source + 0.125, 2.25, -3.5),
                size=0.75,
                mass=5.125,
                center_of_mass=(source + 0.5, 2.0, -3.0),
                owner_rank=source,
            ),
            ParticleRecord(
                global_id=10**6 + source,
                position=(source + 0.25, -1.5, 7.75),
                mass=0.0,
                owner_rank=source,
            ),
        )
        self.assertEqual(received, expected)
        self.assertIsInstance(received[0], AggregateNodeRecord)
        self.assertIsInstance(received[1], ParticleRecord)
        self.assertEqual(tuple(record.owner_rank for record in received), (source, source))
        self.assertEqual(received[1].global_id, 10**6 + source)
        self.assertEqual(received[1].mass, 0.0)

    def test_unequal_record_counts_and_empty_destinations_are_supported(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        records_by_receiver = [[] for _ in range(size)]
        for destination in range(size):
            count = (rank * 3 + destination) % 4
            records_by_receiver[destination] = [
                ParticleRecord(
                    global_id=rank * 10000 + destination * 100 + index,
                    position=(rank + 0.125, destination + 0.25, index + 0.5),
                    mass=float(index),
                    owner_rank=rank,
                )
                for index in range(count)
            ]

        received = exchange_let_records(comm, records_by_receiver)
        expected = []
        for source in range(size):
            count = (source * 3 + rank) % 4
            expected.extend(
                ParticleRecord(
                    global_id=source * 10000 + rank * 100 + index,
                    position=(source + 0.125, rank + 0.25, index + 0.5),
                    mass=float(index),
                    owner_rank=source,
                )
                for index in range(count)
            )
        self.assertEqual(received, tuple(expected))

    def test_zero_records_sent_and_received(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        size = comm.Get_size()
        records_by_receiver = [[] for _ in range(size)]
        if size > 1 and rank == 0:
            records_by_receiver[1] = [ParticleRecord(99, (1, 2, 3), 1, 0)]
        received = exchange_let_records(comm, records_by_receiver)
        if size == 1 or rank == 0 or rank > 1:
            self.assertEqual(received, ())
        else:
            self.assertEqual(received, (ParticleRecord(99, (1, 2, 3), 1, 0),))

    def test_local_invalid_record_fails_coherently_before_data_collectives(self):
        comm = MPI.COMM_WORLD
        rank = comm.Get_rank()
        records_by_receiver = [[] for _ in range(comm.Get_size())]
        if rank == 0:
            records_by_receiver[0] = [object()]
        with self.assertRaisesRegex(TypeError, "Preparación LET inválida en rango 0"):
            exchange_let_records(comm, records_by_receiver)
        messages = comm.allgather("raised")
        self.assertEqual(messages, ["raised"] * comm.Get_size())


if __name__ == "__main__":
    unittest.main()
