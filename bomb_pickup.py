"""Conservative bomb-pickup decisions for AgentWars.

The pickup strategy only pursues a currently reported pickup along cells known
clear in the current vision window. It leaves movement and survival decisions
to the caller whenever that cannot be established.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from client import CENTRE, DIR_DELTAS, DIRECTIONS, BoardState, Direction, TurnState

Coord = tuple[int, int]


@dataclass(frozen=True, slots=True)
class PickupAssessment:
    """One turn's pickup facts and the move, if any, that follows from them."""

    bomb_visible: bool
    owns_bomb: bool
    centre_occupied: bool
    chebyshev_distance: int
    path_distance: int | None
    opponent_distance: int | None
    opponent_distance_known: bool
    safe_to_approach: bool
    direction: Direction | None
    reason: str


def choose_bomb_pickup_move(
    state: TurnState,
    *,
    assessment: PickupAssessment | None = None,
) -> Direction | None:
    """Return a validated pickup move, or ``None`` when it is uncertain/unsafe."""
    return (assessment or assess_bomb_pickup(state)).direction


def assess_bomb_pickup(state: TurnState) -> PickupAssessment:
    """Assess only routes and exits supported by the current board observation.

    `opp_last_seen` is deliberately not used to claim safety or estimate a
    race: it is historical information, not the opponent's current position.
    """
    board = state.board
    pos = board.pos
    pickup = bool(state.pickup)
    carrying = bool(state.has_bomb)
    occupied = pos == CENTRE or board.opp == CENTRE
    distance = _chebyshev(pos, CENTRE)

    def result(
        reason: str,
        *,
        path_distance: int | None = None,
        direction: Direction | None = None,
    ) -> PickupAssessment:
        return PickupAssessment(
            bomb_visible=pickup,
            owns_bomb=carrying,
            centre_occupied=occupied,
            chebyshev_distance=distance,
            path_distance=path_distance,
            opponent_distance=None,
            opponent_distance_known=False,
            safe_to_approach=direction is not None,
            direction=direction,
            reason=reason,
        )

    if carrying:
        return result("already_carrying")
    if state.placed is not None:
        return result("bomb_already_placed")
    if not pickup:
        return result("pickup_unavailable")
    if pos != state.pos:
        return result("position_mismatch")
    if pos == CENTRE:
        # Do not move off the centre based on an unverified spawn mechanic.
        return result("already_at_centre")

    path = _known_path(board, pos, CENTRE)
    if path is None or len(path) < 2:
        return result("no_known_clear_path")
    if not _has_known_escape(board, path):
        return result("no_known_escape", path_distance=len(path) - 1)

    direction = _direction_between(path[0], path[1])
    legal_moves = board.legal_moves()
    if (
        direction is None
        or direction not in legal_moves
        or not board.is_legal_move(direction)
    ):
        return result("first_step_not_legal", path_distance=len(path) - 1)

    return result(
        "known_clear_route",
        path_distance=len(path) - 1,
        direction=direction,
    )


def _known_clear(board: BoardState, cell: Coord) -> bool:
    """Whether a cell is currently observed and has no reported blocker."""
    if not board.in_bounds(*cell):
        return False
    currently_visible = board.in_vision(*cell)
    previously_seen = cell in board.visited_vision
    if not (currently_visible and previously_seen):
        return False
    if cell in board.obstacles or cell in board.trails:
        return False
    if board.opp is not None and cell == board.opp:
        return False
    if board.placed is not None and cell == board.placed.pos:
        return False
    return True


def _known_path(board: BoardState, start: Coord, goal: Coord) -> list[Coord] | None:
    """Find a path entirely through cells known clear in this turn's vision."""
    if start == goal:
        return [start]
    # The agent's current square is necessarily the search origin. Every
    # subsequent square, including the centre, must be known clear.
    previous: dict[Coord, Coord | None] = {start: None}
    queue: deque[Coord] = deque([start])
    while queue:
        current = queue.popleft()
        for direction in DIRECTIONS:
            nxt = _step(current, direction)
            if nxt is None or nxt in previous or not _known_clear(board, nxt):
                continue
            previous[nxt] = current
            if nxt == goal:
                return _reconstruct(previous, goal)
            queue.append(nxt)
    return None


def _has_known_escape(board: BoardState, path: list[Coord]) -> bool:
    """Require a clear exit from the pickup and a known onward step.

    Every square occupied or departed along the approach becomes a trail, so
    those route cells cannot be counted as post-pickup exits.
    """
    route_cells = set(path)
    for direction in DIRECTIONS:
        exit_cell = _step(CENTRE, direction)
        if exit_cell is None or exit_cell in route_cells:
            continue
        if not _known_clear(board, exit_cell):
            continue
        for onward_direction in DIRECTIONS:
            onward = _step(exit_cell, onward_direction)
            if onward is None or onward == CENTRE or onward in route_cells:
                continue
            if _known_clear(board, onward):
                return True
    return False


def _step(origin: Coord, direction: Direction) -> Coord | None:
    delta = DIR_DELTAS.get(direction)
    if delta is None:
        return None
    return (origin[0] + delta[0], origin[1] + delta[1])


def _direction_between(src: Coord, dst: Coord) -> Direction | None:
    delta = (dst[0] - src[0], dst[1] - src[1])
    for direction, step in DIR_DELTAS.items():
        if step == delta:
            return direction
    return None


def _reconstruct(previous: dict[Coord, Coord | None], goal: Coord) -> list[Coord]:
    path = [goal]
    cursor: Coord | None = goal
    while cursor is not None:
        parent = previous[cursor]
        if parent is None:
            break
        path.append(parent)
        cursor = parent
    path.reverse()
    return path


def _chebyshev(a: Coord, b: Coord) -> int:
    return max(abs(a[0] - b[0]), abs(a[1] - b[1]))
