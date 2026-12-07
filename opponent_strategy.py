"""Read-only opponent observations and conservative movement estimates."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from client import CENTRE, DIR_DELTAS, DIRECTIONS, BoardState, Coord, Direction, TurnState

CellStatus = Literal["known_clear", "blocked", "uncertain"]
ThreatClass = Literal[
    "visible_adjacent",
    "visible_not_adjacent",
    "hidden_uncertain",
    "position_unknown",
]


@dataclass(frozen=True, slots=True)
class OpponentMoveCandidate:
    """One neighbouring destination and what our current information says."""

    direction: Direction
    destination: Coord
    status: CellStatus
    reason: str


@dataclass(frozen=True, slots=True)
class OpponentAssessment:
    """Opponent facts and estimates, with hidden or stale data marked clearly."""

    opponent_visible: bool
    opponent_position: Coord | None
    last_seen_position: Coord | None
    last_seen_is_historical: bool
    candidate_moves: tuple[OpponentMoveCandidate, ...]
    geometric_distance_to_centre: int | None
    last_seen_distance_to_centre: int | None
    known_clear_path_distance: int | None
    pickup_available: bool
    threat_classification: ThreatClass
    threat_is_uncertain: bool


def assess_opponent(state: TurnState) -> OpponentAssessment:
    """Summarize opponent information without choosing our movement.

    Current position and paths are reported only when the opponent is visible.
    A last-seen coordinate is retained as historical context and never used as
    the opponent's current position. The threat label describes observed
    proximity only; it does not infer intent or an attack.
    """
    board = state.board
    opponent = board.opp
    visible = opponent is not None
    last_seen = board.opp_last_seen

    if not visible:
        threat: ThreatClass = "hidden_uncertain" if last_seen is not None else "position_unknown"
        return OpponentAssessment(
            opponent_visible=False,
            opponent_position=None,
            last_seen_position=last_seen,
            last_seen_is_historical=last_seen is not None,
            candidate_moves=(),
            geometric_distance_to_centre=None,
            last_seen_distance_to_centre=(
                _chebyshev(last_seen, CENTRE) if last_seen is not None else None
            ),
            known_clear_path_distance=None,
            pickup_available=bool(state.pickup),
            threat_classification=threat,
            threat_is_uncertain=True,
        )

    assert opponent is not None
    distance = _chebyshev(opponent, CENTRE)
    candidates = tuple(
        _candidate(board, opponent, direction) for direction in DIRECTIONS
    )
    threat = "visible_adjacent" if _chebyshev(opponent, board.pos) <= 1 else "visible_not_adjacent"

    return OpponentAssessment(
        opponent_visible=True,
        opponent_position=opponent,
        last_seen_position=last_seen,
        last_seen_is_historical=False,
        candidate_moves=candidates,
        geometric_distance_to_centre=distance,
        last_seen_distance_to_centre=None,
        known_clear_path_distance=_known_clear_path_distance(board, opponent),
        pickup_available=bool(state.pickup),
        threat_classification=threat,
        threat_is_uncertain=False,
    )


def _candidate(
    board: BoardState, opponent: Coord, direction: Direction
) -> OpponentMoveCandidate:
    delta = DIR_DELTAS[direction]
    destination = (opponent[0] + delta[0], opponent[1] + delta[1])
    status, reason = _cell_status(board, destination)
    return OpponentMoveCandidate(direction, destination, status, reason)


def _cell_status(board: BoardState, cell: Coord) -> tuple[CellStatus, str]:
    """Classify a possible destination without treating fog as open terrain."""
    if not board.in_bounds(*cell):
        return "blocked", "out_of_bounds"
    if cell in board.obstacles:
        return "blocked", "known_obstacle"
    if cell == board.pos:
        return "blocked", "our_current_position"
    if board.placed is not None and cell == board.placed.pos:
        return "uncertain", "placed_bomb_movement_rule_not_exposed"

    currently_visible = board.in_vision(*cell)
    previously_seen = cell in board.visited_vision
    if currently_visible and previously_seen:
        if cell in board.trails:
            return "blocked", "currently_observed_trail"
        return "known_clear", "currently_observed_without_blocker"

    if cell in board.trails:
        return "uncertain", "remembered_trail_outside_current_vision"
    return "uncertain", "outside_current_vision"


def _known_clear_path_distance(board: BoardState, start: Coord) -> int | None:
    """Return a shortest path length using only currently visible clear cells."""
    if start == CENTRE:
        return 0
    if not _is_known_clear(board, CENTRE):
        return None

    distances = {start: 0}
    queue: deque[Coord] = deque([start])
    while queue:
        current = queue.popleft()
        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            nxt = (current[0] + dr, current[1] + dc)
            if nxt in distances or not _is_known_clear(board, nxt):
                continue
            distances[nxt] = distances[current] + 1
            if nxt == CENTRE:
                return distances[nxt]
            queue.append(nxt)
    return None


def _is_known_clear(board: BoardState, cell: Coord) -> bool:
    if not board.in_bounds(*cell):
        return False
    if not board.in_vision(*cell) or cell not in board.visited_vision:
        return False
    if cell in board.obstacles or cell in board.trails or cell == board.pos:
        return False
    if board.placed is not None and cell == board.placed.pos:
        return False
    return True


def _chebyshev(a: Coord, b: Coord) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
