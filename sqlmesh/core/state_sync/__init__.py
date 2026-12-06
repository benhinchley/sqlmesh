"""
# StateSync

State sync is how SQLMesh keeps track of environments and their states, e.g. snapshots.

# StateReader

StateReader provides a subset of the functionalities of the StateSync class. As its name
implies, it only allows for read-only operations on snapshots and environment states.
It is all a client that only plans needs.

# StateWriter, StateAdmin and StateBackend

StateWriter holds the writes units make when they run, and StateAdmin the maintenance of
the store itself (migrate, rollback, export, import). A StateBackend reads and writes, which
is what a runtime needs; StateSync is a StateBackend that is also a StateAdmin.

# EngineAdapterStateSync

The provided `sqlmesh.core.state_sync.EngineAdapterStateSync` leverages an existing engine
adapter to read and write state to the underlying data store.
"""

from sqlmesh.core.state_sync.base import (
    StateAdmin as StateAdmin,
    StateBackend as StateBackend,
    StateReader as StateReader,
    StateSync as StateSync,
    StateWriter as StateWriter,
    Versions as Versions,
)
from sqlmesh.core.state_sync.cache import CachingStateSync as CachingStateSync
from sqlmesh.core.state_sync.db import EngineAdapterStateSync as EngineAdapterStateSync
