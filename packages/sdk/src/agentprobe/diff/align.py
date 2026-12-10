"""Deterministic step sequence alignment and reorder detection for agent runs.

Complexity:
    - Exact Needleman-Wunsch global alignment runs in O(N * M) time and space when
      N * M <= MAX_EXACT_MATRIX_CELLS (250,000, e.g. up to ~500 x 500 steps).
    - Above that threshold, falls back deterministically to banded Needleman-Wunsch
      with band half-width BAND_HALF_WIDTH (64), bounding runtime to O((N + M) * W).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from agentprobe.diff.models import StepDescriptor

MAX_EXACT_MATRIX_CELLS = 250_000
BAND_HALF_WIDTH = 64
GAP_PENALTY = -1.5


def argument_similarity(args_a: Any, args_b: Any) -> float:
    """Compute a structural similarity score in [0.0, 1.0] between two step arguments."""
    if args_a == args_b:
        return 1.0
    if isinstance(args_a, dict) and isinstance(args_b, dict):
        all_keys = set(args_a.keys()) | set(args_b.keys())
        if not all_keys:
            return 1.0
        score_sum = 0.0
        for key in all_keys:
            if key in args_a and key in args_b:
                score_sum += 0.5 + (0.5 * argument_similarity(args_a[key], args_b[key]))
        return score_sum / len(all_keys)
    if isinstance(args_a, list) and isinstance(args_b, list):
        max_len = max(len(args_a), len(args_b))
        if max_len == 0:
            return 1.0
        common = min(len(args_a), len(args_b))
        item_sum = sum(argument_similarity(args_a[i], args_b[i]) for i in range(common))
        return item_sum / max_len
    try:
        sa = json.dumps(args_a, sort_keys=True, default=str)
        sb = json.dumps(args_b, sort_keys=True, default=str)
    except Exception:
        sa, sb = str(args_a), str(args_b)
    if sa == sb:
        return 1.0
    tok_a = set(sa.lower().split())
    tok_b = set(sb.lower().split())
    if not tok_a and not tok_b:
        return 1.0
    if not tok_a or not tok_b:
        return 0.0
    return len(tok_a & tok_b) / len(tok_a | tok_b)


def _pair_score(step_a: StepDescriptor, step_b: StepDescriptor) -> float:
    """Score pairing two steps; guarantees same kind+name aligns as change over delete+add."""
    if step_a.kind != step_b.kind:
        return -10.0  # Strongly forbid aligning different kinds (e.g. LLM with TOOL)
    if step_a.name != step_b.name:
        # Prefer gap (-1.5 * 2 = -3.0) + reorder pass over forcing unrelated tools together
        return -4.0
    if step_a.fingerprint == step_b.fingerprint:
        return 4.0
    arg_sim = argument_similarity(step_a.args, step_b.args)
    return 1.0 + (2.0 * arg_sim)


@dataclass
class AlignedPair:
    """Raw alignment pair before reorder pairing."""

    index_a: int | None
    index_b: int | None


@dataclass
class AlignmentOutput:
    """Alignment pairs plus detected cross-position reorders."""

    pairs: list[AlignedPair]
    reordered_pairs: list[tuple[int, int]]  # (index_a, index_b)
    algorithm: str


def _exact_needleman_wunsch(
    steps_a: list[StepDescriptor], steps_b: list[StepDescriptor]
) -> list[AlignedPair]:
    n, m = len(steps_a), len(steps_b)
    dp: list[list[float]] = [[0.0] * (m + 1) for _ in range(n + 1)]
    back: list[list[int]] = [[0] * (m + 1) for _ in range(n + 1)]  # 0:diag, 1:up(del), 2:left(ins)

    for i in range(1, n + 1):
        dp[i][0] = i * GAP_PENALTY
        back[i][0] = 1
    for j in range(1, m + 1):
        dp[0][j] = j * GAP_PENALTY
        back[0][j] = 2

    for i in range(1, n + 1):
        sa = steps_a[i - 1]
        for j in range(1, m + 1):
            sb = steps_b[j - 1]
            diag = dp[i - 1][j - 1] + _pair_score(sa, sb)
            up = dp[i - 1][j] + GAP_PENALTY
            left = dp[i][j - 1] + GAP_PENALTY
            if diag >= up and diag >= left:
                dp[i][j] = diag
                back[i][j] = 0
            elif up >= left:
                dp[i][j] = up
                back[i][j] = 1
            else:
                dp[i][j] = left
                back[i][j] = 2

    pairs: list[AlignedPair] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back[i][j]
        if i > 0 and j > 0 and move == 0:
            pairs.append(AlignedPair(index_a=i - 1, index_b=j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            pairs.append(AlignedPair(index_a=i - 1, index_b=None))
            i -= 1
        else:
            pairs.append(AlignedPair(index_a=None, index_b=j - 1))
            j -= 1

    pairs.reverse()
    return pairs


def _banded_needleman_wunsch(
    steps_a: list[StepDescriptor],
    steps_b: list[StepDescriptor],
    half_width: int = BAND_HALF_WIDTH,
) -> list[AlignedPair]:
    """O((N + M) * W) banded global alignment fallback for very long step sequences."""
    n, m = len(steps_a), len(steps_b)
    width = max(half_width, abs(n - m) + 16)
    neg_inf = float("-inf")
    dp: dict[tuple[int, int], float] = {(0, 0): 0.0}
    back: dict[tuple[int, int], int] = {}

    for i in range(0, n + 1):
        center = int(round(i * (m / max(1, n))))
        j_start = max(0, center - width)
        j_end = min(m, center + width)
        for j in range(j_start, j_end + 1):
            if i == 0 and j == 0:
                continue
            best = neg_inf
            move = 1
            if i > 0 and j > 0 and (i - 1, j - 1) in dp:
                diag = dp[(i - 1, j - 1)] + _pair_score(steps_a[i - 1], steps_b[j - 1])
                if diag > best:
                    best = diag
                    move = 0
            if i > 0 and (i - 1, j) in dp:
                up = dp[(i - 1, j)] + GAP_PENALTY
                if up >= best:
                    best = up
                    move = 1
            if j > 0 and (i, j - 1) in dp:
                left = dp[(i, j - 1)] + GAP_PENALTY
                if left >= best:
                    best = left
                    move = 2
            dp[(i, j)] = best
            back[(i, j)] = move

    pairs: list[AlignedPair] = []
    i, j = n, m
    while i > 0 or j > 0:
        move = back.get((i, j), 1 if i > 0 else 2)
        if i > 0 and j > 0 and move == 0:
            pairs.append(AlignedPair(index_a=i - 1, index_b=j - 1))
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or move == 1):
            pairs.append(AlignedPair(index_a=i - 1, index_b=None))
            i -= 1
        else:
            pairs.append(AlignedPair(index_a=None, index_b=j - 1))
            j -= 1

    pairs.reverse()
    return pairs


def align_steps(steps_a: list[StepDescriptor], steps_b: list[StepDescriptor]) -> AlignmentOutput:
    """Align baseline and candidate step sequences and detect reordered steps separately from adds/removes."""
    n, m = len(steps_a), len(steps_b)
    if n == 0 and m == 0:
        return AlignmentOutput(pairs=[], reordered_pairs=[], algorithm="needleman_wunsch")

    if n * m <= MAX_EXACT_MATRIX_CELLS:
        pairs = _exact_needleman_wunsch(steps_a, steps_b)
        algo = "needleman_wunsch"
    else:
        pairs = _banded_needleman_wunsch(steps_a, steps_b)
        algo = "banded_needleman_wunsch"

    # Reorder detection pass: match REMOVED steps against ADDED steps with the same (kind, name)
    removed_indices = [p.index_a for p in pairs if p.index_a is not None and p.index_b is None]
    added_indices = [p.index_b for p in pairs if p.index_a is None and p.index_b is not None]

    candidate_matches: list[tuple[float, int, int]] = []
    for idx_a in removed_indices:
        sa = steps_a[idx_a]
        for idx_b in added_indices:
            sb = steps_b[idx_b]
            if sa.kind == sb.kind and sa.name == sb.name:
                # Score identical fingerprint highest, then arg similarity
                sim = (
                    1.0
                    if sa.fingerprint == sb.fingerprint
                    else argument_similarity(sa.args, sb.args)
                )
                candidate_matches.append((sim, idx_a, idx_b))

    # Greedy stable matching descending by similarity, tie-broken by original indices
    candidate_matches.sort(key=lambda item: (-item[0], item[1], item[2]))
    used_a: set[int] = set()
    used_b: set[int] = set()
    reordered_pairs: list[tuple[int, int]] = []
    for _sim, idx_a, idx_b in candidate_matches:
        if idx_a not in used_a and idx_b not in used_b:
            used_a.add(idx_a)
            used_b.add(idx_b)
            reordered_pairs.append((idx_a, idx_b))

    reordered_pairs.sort(key=lambda pair: (pair[0], pair[1]))
    return AlignmentOutput(pairs=pairs, reordered_pairs=reordered_pairs, algorithm=algo)
