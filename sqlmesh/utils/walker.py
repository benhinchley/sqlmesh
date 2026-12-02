# SPDX-License-Identifier: Apache-2.0
"""A walker over a dependency graph that does no I/O and starts no threads.

The walker only tracks which nodes are ready, running, finished, failed or skipped.
Callers decide how and where ready nodes run: a thread pool, a durable workflow, or
one job per node. Given the same calls, it always returns the same answers, so it can
run inside workflow code that must be deterministic.
"""

from __future__ import annotations

import typing as t

H = t.TypeVar("H", bound=t.Hashable)


class GraphWalker(t.Generic[H]):
    """Tracks progress through a graph in dependency order.

    A node is ready once every node it depends on has finished successfully. When a node
    fails, every node downstream of it is skipped.

    Args:
        upstream: Each node mapped to the nodes it depends on. Every node must be a key.
        concurrency_keys: Optional keys per node, such as "gateway:bq". A node is not ready
            while any of its keys has as many nodes running as its limit.
        limits: The maximum number of running nodes per concurrency key.
    """

    def __init__(
        self,
        upstream: t.Mapping[H, t.Iterable[H]],
        concurrency_keys: t.Optional[t.Mapping[H, t.Iterable[str]]] = None,
        limits: t.Optional[t.Mapping[str, int]] = None,
    ):
        self._order = {node: index for index, node in enumerate(upstream)}
        self._downstream: t.Dict[H, t.List[H]] = {node: [] for node in upstream}
        self._waiting_on: t.Dict[H, int] = {}
        for node, parents in upstream.items():
            parents = set(parents)
            self._waiting_on[node] = len(parents)
            for parent in parents:
                if parent not in self._downstream:
                    raise ValueError(f"Node {parent!r} is a dependency but not a node")
                self._downstream[parent].append(node)

        self._keys = {node: tuple(keys) for node, keys in (concurrency_keys or {}).items()}
        self._limits = dict(limits or {})
        self._running_per_key: t.Dict[str, int] = {}

        self._ready: t.Set[H] = {node for node, count in self._waiting_on.items() if not count}
        self._running: t.Set[H] = set()
        self._succeeded: t.List[H] = []
        self._failed: t.List[H] = []
        self._skipped: t.List[H] = []
        self._skipped_set: t.Set[H] = set()

    def ready(self) -> t.List[H]:
        """Nodes that can start now, in the order they were given."""
        in_flight = dict(self._running_per_key)
        result = []
        for node in sorted(self._ready, key=self._order.__getitem__):
            keys = self._keys.get(node, ())
            if any(
                key in self._limits and in_flight.get(key, 0) >= self._limits[key] for key in keys
            ):
                continue
            # Count this node so later nodes respect the limit within one call.
            for key in keys:
                in_flight[key] = in_flight.get(key, 0) + 1
            result.append(node)
        return result

    def start(self, node: H) -> None:
        if node not in self._ready:
            raise ValueError(f"Node {node!r} is not ready")
        self._ready.discard(node)
        self._running.add(node)
        for key in self._keys.get(node, ()):
            self._running_per_key[key] = self._running_per_key.get(key, 0) + 1

    def finish(self, node: H, failed: bool = False) -> t.List[H]:
        """Records that a running node finished.

        Returns:
            The nodes skipped because of this failure, in the order they were given.
        """
        if node not in self._running:
            raise ValueError(f"Node {node!r} is not running")
        self._running.discard(node)
        for key in self._keys.get(node, ()):
            self._running_per_key[key] -= 1

        if not failed:
            self._succeeded.append(node)
            for child in self._downstream[node]:
                self._waiting_on[child] -= 1
                if not self._waiting_on[child] and child not in self._skipped_set:
                    self._ready.add(child)
            return []

        self._failed.append(node)
        newly_skipped = []
        stack = list(self._downstream[node])
        while stack:
            child = stack.pop()
            if child in self._skipped_set:
                continue
            self._skipped_set.add(child)
            self._ready.discard(child)
            newly_skipped.append(child)
            stack.extend(self._downstream[child])
        newly_skipped.sort(key=self._order.__getitem__)
        self._skipped.extend(newly_skipped)
        return newly_skipped

    @property
    def done(self) -> bool:
        return not self._ready and not self._running

    @property
    def running(self) -> t.Set[H]:
        return set(self._running)

    @property
    def succeeded(self) -> t.List[H]:
        return list(self._succeeded)

    @property
    def failed(self) -> t.List[H]:
        return list(self._failed)

    @property
    def skipped(self) -> t.List[H]:
        return list(self._skipped)
