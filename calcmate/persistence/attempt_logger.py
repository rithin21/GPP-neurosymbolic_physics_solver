"""Phase 9: where each solve attempt is recorded.

The pipeline depends only on the AttemptLogger interface (dependency
inversion); swap the implementation without touching the pipeline.
"""

from __future__ import annotations

from typing import Protocol

from calcmate.models import AttemptLog


class AttemptLogger(Protocol):
    def log_attempt(self, log: AttemptLog) -> None:
        ...


class NoopAttemptLogger:
    """Keeps logs in memory. The default today."""

    def __init__(self) -> None:
        self.logs: list[AttemptLog] = []

    def log_attempt(self, log: AttemptLog) -> None:
        self.logs.append(log)


class PostgresAttemptLogger:
    """PostgreSQL logging boundary (schema in schema/postgres.sql).

    Intentionally does not open a connection yet: it defines the contract,
    so wiring psycopg/SQLAlchemy later won't change the solving pipeline.
    """

    def log_attempt(self, log: AttemptLog) -> None:
        raise NotImplementedError("Configure a PostgreSQL client before using PostgresAttemptLogger.")
