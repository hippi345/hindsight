"""HINDSIGHT_API_DB_ACQUIRE_TIMEOUT must bound the wait it names (#3002).

The value was only passed to ``asyncpg.create_pool(timeout=...)``, which is a
*connect* kwarg — how long establishing a new connection may take. The wait the
knob is named for, ``Pool.acquire()`` blocking until a connection frees up, was
left at asyncpg's default of "wait forever", so pool exhaustion never surfaced
as an error: it just hung, and none of the deployment's configured timeouts
applied.

Deterministic (no DB): a fake pool records the kwargs acquire() is called with.
"""

from contextlib import asynccontextmanager

import pytest

from hindsight_api.engine.db.postgresql import PostgreSQLBackend


class _FakeConn:
    @asynccontextmanager
    async def transaction(self):
        yield

    def is_in_transaction(self) -> bool:
        return False


class _FakePool:
    def __init__(self):
        self.acquire_kwargs: list[dict] = []

    def acquire(self, **kwargs):
        self.acquire_kwargs.append(kwargs)

        @asynccontextmanager
        async def _cm():
            yield _FakeConn()

        return _cm()

    def get_size(self):
        return 1

    def get_idle_size(self):
        return 1

    def get_max_size(self):
        return 1


def _backend(acquire_timeout: float | None) -> tuple[PostgreSQLBackend, _FakePool]:
    """Build a backend around a fake pool, skipping initialize()'s real connect."""
    backend = PostgreSQLBackend()
    pool = _FakePool()
    backend._pool = pool
    backend._acquire_timeout_s = acquire_timeout
    return backend, pool


@pytest.mark.asyncio
async def test_acquire_passes_the_configured_timeout():
    backend, pool = _backend(30.0)

    async with backend.acquire():
        pass

    assert pool.acquire_kwargs == [{"timeout": 30.0}]


@pytest.mark.asyncio
async def test_transaction_passes_the_configured_timeout():
    """transaction() acquires too — it must not keep the unbounded default."""
    backend, pool = _backend(30.0)

    async with backend.transaction():
        pass

    assert pool.acquire_kwargs == [{"timeout": 30.0}]


@pytest.mark.asyncio
async def test_zero_restores_the_unbounded_wait():
    """0 is the documented escape hatch for deployments that would rather queue
    than fail; asyncpg reads timeout=None as 'wait forever'."""
    backend, pool = _backend(None)

    async with backend.acquire():
        pass

    assert pool.acquire_kwargs == [{"timeout": None}]


# ---------------------------------------------------------------------------
# Oracle (#7830): acquire_timeout must reach create_pool_async, not be dropped
# ---------------------------------------------------------------------------

import oracledb


class _FakeOraclePool:
    async def close(self, force: bool = False) -> None:
        pass


@pytest.fixture
def _patch_oracle_create_pool(monkeypatch):
    """Record kwargs passed to oracledb.create_pool_async during initialize()."""
    from hindsight_api.engine.db import oracle as oracle_mod

    captured: list[dict] = []

    def fake_create_pool_async(**kwargs):
        captured.append(kwargs)
        return _FakeOraclePool()

    monkeypatch.setattr(oracledb, "create_pool_async", fake_create_pool_async)
    monkeypatch.setattr(oracle_mod, "_import_oracledb", lambda: oracledb)

    return captured, oracle_mod


@pytest.mark.asyncio
async def test_oracle_initialize_passes_timed_wait_to_create_pool(_patch_oracle_create_pool):
    captured, oracle_mod = _patch_oracle_create_pool
    backend = oracle_mod.OracleBackend()
    await backend.initialize(
        "oracle://user:pass@localhost:1521/FREEPDB1",
        min_size=1,
        max_size=1,
        acquire_timeout=2,
    )

    assert len(captured) == 1
    assert captured[0]["getmode"] == oracledb.POOL_GETMODE_TIMEDWAIT
    assert captured[0]["wait_timeout"] == 2000


@pytest.mark.asyncio
async def test_oracle_initialize_zero_skips_timed_wait(_patch_oracle_create_pool):
    """0 is the documented escape hatch: wait for a free connection indefinitely."""
    captured, oracle_mod = _patch_oracle_create_pool
    backend = oracle_mod.OracleBackend()
    await backend.initialize(
        "oracle://user:pass@localhost:1521/FREEPDB1",
        min_size=1,
        max_size=1,
        acquire_timeout=0,
    )

    assert len(captured) == 1
    assert "getmode" not in captured[0]
    assert "wait_timeout" not in captured[0]
