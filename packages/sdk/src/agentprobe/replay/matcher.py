"""Thread-safe and asyncio-safe cassette interaction matching algorithms."""

from __future__ import annotations

import threading
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from agentprobe.cassette.models import Cassette, Interaction

if TYPE_CHECKING:
    from agentprobe.replay.policy import ReplayPolicy


def _is_recorded(interaction: Interaction, policy: ReplayPolicy | None) -> bool:
    if policy is None:
        return True
    kind_attr = interaction.kind if hasattr(policy, interaction.kind) else f"{interaction.kind}s"
    return getattr(policy, kind_attr, "recorded") == "recorded"


class BaseMatcher(ABC):
    """Abstract strategy for matching runtime invocations against cassette interactions."""

    @abstractmethod
    def match(
        self,
        kind: str,
        name: str,
        request: Any,
        fingerprint: str,
    ) -> tuple[Interaction | None, Interaction | None]:
        """Attempt to match an invocation.

        Returns:
            Tuple of (matched_interaction, nearest_candidate_if_miss)
        """

    @abstractmethod
    def get_unconsumed(self) -> list[Interaction]:
        """Return all interactions that were never consumed during replay."""

    def consume_recorded_children(self, parent_index: int) -> int:
        """Mark child interactions whose recorded parent short-circuited as consumed."""
        return 0

    def consume_override_slot(self, kind: str, name: str) -> bool:
        """Consume the earliest matching unconsumed recorded slot when an override executes."""
        return False

    def detect_out_of_order(self, matched: Interaction, actual_step_index: int) -> bool:
        """Return True if a matched interaction executed out of its recorded order."""
        return False


class FingerprintMatcher(BaseMatcher):
    """Matches interactions by deterministic request fingerprint with per-fingerprint occurrence counters.

    This ensures that repeated identical calls consume interactions in sequence, while independent or concurrent
    calls match out of order safely.
    """

    strategy_name: str = "fingerprint"

    def __init__(self, cassette: Cassette, policy: ReplayPolicy | None = None) -> None:
        self.cassette = cassette
        self.policy = policy
        self._lock = threading.Lock()
        self._consumed_indices: set[int] = set()
        self._max_matched_index: int = -1

        # Group interactions by (kind, name, fingerprint) in recorded order
        self._by_key: dict[tuple[str, str, str], list[Interaction]] = {}
        for item in cassette.interactions:
            self._by_key.setdefault((item.kind, item.name, item.request_fingerprint), []).append(
                item
            )

        # Occurrence counter per (kind, name, fingerprint)
        self._key_counters: dict[tuple[str, str, str], int] = {k: 0 for k in self._by_key}

    def match(
        self,
        kind: str,
        name: str,
        request: Any,
        fingerprint: str,
    ) -> tuple[Interaction | None, Interaction | None]:
        with self._lock:
            key = (kind, name, fingerprint)
            candidates = self._by_key.get(key, [])
            current_idx = self._key_counters.get(key, 0)

            while (
                current_idx < len(candidates)
                and candidates[current_idx].index in self._consumed_indices
            ):
                current_idx += 1

            if current_idx < len(candidates):
                interaction = candidates[current_idx]
                self._key_counters[key] = current_idx + 1
                self._consumed_indices.add(interaction.index)
                return interaction, None

            # Miss: Find nearest candidates (e.g. same name or same kind)
            nearest = self._find_nearest(kind, name)
            return None, nearest

    def detect_out_of_order(self, matched: Interaction, actual_step_index: int) -> bool:
        with self._lock:
            # Check if an earlier eligible recorded interaction was skipped OR we went backwards
            earlier_unconsumed = any(
                i.index < matched.index
                and i.index not in self._consumed_indices
                and _is_recorded(i, self.policy)
                and i.parent_index is None
                for i in self.cassette.interactions
            )
            went_backwards = matched.index < self._max_matched_index
            self._max_matched_index = max(self._max_matched_index, matched.index)
            return earlier_unconsumed or went_backwards

    def consume_recorded_children(self, parent_index: int) -> int:
        with self._lock:
            count = 0
            to_check = [parent_index]
            while to_check:
                pid = to_check.pop(0)
                for item in self.cassette.interactions:
                    if (
                        item.parent_index == pid
                        and item.index not in self._consumed_indices
                        and _is_recorded(item, self.policy)
                    ):
                        self._consumed_indices.add(item.index)
                        count += 1
                        to_check.append(item.index)
            return count

    def consume_override_slot(self, kind: str, name: str) -> bool:
        with self._lock:
            for item in self.cassette.interactions:
                if (
                    item.index not in self._consumed_indices
                    and item.kind == kind
                    and item.name == name
                ):
                    self._consumed_indices.add(item.index)
                    return True
            return False

    def _find_nearest(self, kind: str, name: str) -> Interaction | None:
        """Find the earliest unconsumed interaction matching same name or kind for diagnostic reporting."""
        unconsumed = [
            i
            for i in self.cassette.interactions
            if i.index not in self._consumed_indices and _is_recorded(i, self.policy)
        ]
        # First preference: matching name and kind
        for u in unconsumed:
            if u.name == name and u.kind == kind:
                return u
        # Second preference: matching name
        for u in unconsumed:
            if u.name == name:
                return u
        # Third preference: any unconsumed
        return unconsumed[0] if unconsumed else None

    def get_unconsumed(self) -> list[Interaction]:
        with self._lock:
            return [
                i
                for i in self.cassette.interactions
                if i.index not in self._consumed_indices and _is_recorded(i, self.policy)
            ]


class SequentialMatcher(BaseMatcher):
    """Matches interactions strictly by index-based sequential ordering, raising on ordering differences."""

    strategy_name: str = "sequential"

    def __init__(self, cassette: Cassette, policy: ReplayPolicy | None = None) -> None:
        self.cassette = cassette
        self.policy = policy
        self._lock = threading.Lock()
        self._consumed_indices: set[int] = set()
        self._cursor: int = 0

        # Build sequence of expected interactions governed by recorded policy
        self._expected: list[Interaction] = [
            item for item in cassette.interactions if _is_recorded(item, policy)
        ]

    def _advance_consumed_cursor(self) -> None:
        while (
            self._cursor < len(self._expected)
            and self._expected[self._cursor].index in self._consumed_indices
        ):
            self._cursor += 1

    def match(
        self,
        kind: str,
        name: str,
        request: Any,
        fingerprint: str,
    ) -> tuple[Interaction | None, Interaction | None]:
        with self._lock:
            self._advance_consumed_cursor()
            if self._cursor < len(self._expected):
                expected_interaction = self._expected[self._cursor]
                # Check if actual invocation matches the next expected interaction
                if (
                    expected_interaction.kind == kind
                    and expected_interaction.name == name
                    and expected_interaction.request_fingerprint == fingerprint
                ):
                    self._cursor += 1
                    self._consumed_indices.add(expected_interaction.index)
                    return expected_interaction, None
                else:
                    # Mismatch: Return None and the expected candidate interaction that was anticipated
                    return None, expected_interaction

            # If all expected interactions are already consumed, any new call is a miss
            unconsumed = [
                i
                for i in self.cassette.interactions
                if i.index not in self._consumed_indices and _is_recorded(i, self.policy)
            ]
            nearest = unconsumed[0] if unconsumed else None
            return None, nearest

    def consume_recorded_children(self, parent_index: int) -> int:
        with self._lock:
            count = 0
            to_check = [parent_index]
            while to_check:
                pid = to_check.pop(0)
                for item in self.cassette.interactions:
                    if (
                        item.parent_index == pid
                        and item.index not in self._consumed_indices
                        and _is_recorded(item, self.policy)
                    ):
                        self._consumed_indices.add(item.index)
                        count += 1
                        to_check.append(item.index)
            self._advance_consumed_cursor()
            return count

    def consume_override_slot(self, kind: str, name: str) -> bool:
        with self._lock:
            for item in self._expected:
                if (
                    item.index not in self._consumed_indices
                    and item.kind == kind
                    and item.name == name
                ):
                    self._consumed_indices.add(item.index)
                    self._advance_consumed_cursor()
                    return True
            return False

    def get_unconsumed(self) -> list[Interaction]:
        with self._lock:
            self._advance_consumed_cursor()
            return [
                i for i in self._expected[self._cursor :] if i.index not in self._consumed_indices
            ]


def create_matcher(
    cassette: Cassette,
    matcher_type: str = "fingerprint",
    policy: ReplayPolicy | None = None,
) -> BaseMatcher:
    """Factory creating appropriate matcher strategy."""
    m_type = matcher_type.lower().strip()
    if m_type == "sequential":
        return SequentialMatcher(cassette, policy=policy)
    return FingerprintMatcher(cassette, policy=policy)
