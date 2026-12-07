"""Advisory assessment for placing the carried AgentWars bomb."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Literal

from client import BOMB_COUNTDOWNS, BoardState, Coord, DIRECTIONS, DIR_DELTAS, TurnState

EscapeStatus = Literal["known", "uncertain", "unavailable"]
Recommendation = Literal["safe_to_consider", "unsafe", "uncertain"]


@dataclass(frozen=True, slots=True)
class BombPlacementAssessment:
    """Facts and conservative recommendation; this type does not choose an action."""

    has_bomb: bool
    another_bomb_active: bool
    position: Coord
    blast_area: frozenset[Coord]
    opponent_visible: bool
    opponent_visible_inside_blast: bool
    known_escape_route_exists: bool
    escape_route_uncertain: bool
    escape_status: EscapeStatus
    escape_path_distance: int | None
    countdown_values: tuple[int, ...]
    countdown_timing_sufficiently_understood: bool
    recommendation: Recommendation
    reason: str


def assess_bomb_placement(state: TurnState) -> BombPlacementAssessment:
    """Assess documented placement facts without placing a bomb or choosing movement.

    The available documentation does not define exactly when the fuse is
    decremented relative to a turn's action. Therefore no route can currently
    be certified as safe before detonation.
    """
    board = state.board
    position = state.pos
    has_bomb = bool(state.has_bomb)
    another_active = state.placed is not None or board.placed is not None
    blast = _blast_area(position, board)
    opponent = state.opp
    opponent_visible = opponent is not None
    opponent_inside = opponent_visible and opponent in blast

    if position != board.pos:
        escape_status: EscapeStatus = "uncertain"
        path_distance = None
    else:
        path_distance = _known_escape_distance(board, position, blast)
        if path_distance is not None:
            escape_status = "known"
        elif _possible_escape_uses_unknown(board, position, blast):
            escape_status = "uncertain"
        else:
            escape_status = "unavailable"

    timing_understood = False
    if not has_bomb:
        recommendation: Recommendation = "unsafe"
        reason = "no_bomb_available"
    elif another_active:
        recommendation = "unsafe"
        reason = "another_bomb_already_active"
    elif escape_status == "unavailable":
        recommendation = "unsafe"
        reason = "no_escape_route"
    else:
        # Even a currently known geometric route is not certified safe when
        # the fuse/action ordering is undocumented. Unknown paths stay uncertain.
        recommendation = "uncertain"
        if escape_status == "uncertain":
            reason = "escape_route_depends_on_unknown_cells"
        elif opponent_inside:
            reason = "opponent_currently_in_blast_area_but_future_position_unknown"
        else:
            reason = "countdown_timing_undocumented"

    return BombPlacementAssessment(
        has_bomb=has_bomb,
        another_bomb_active=another_active,
        position=position,
        blast_area=blast,
        opponent_visible=opponent_visible,
        opponent_visible_inside_blast=bool(opponent_inside),
        known_escape_route_exists=escape_status == "known",
        escape_route_uncertain=escape_status == "uncertain",
        escape_status=escape_status,
        escape_path_distance=path_distance,
        countdown_values=tuple(BOMB_COUNTDOWNS),
        countdown_timing_sufficiently_understood=timing_understood,
        recommendation=recommendation,
        reason=reason,
    )


def _blast_area(position: Coord, board: BoardState) -> frozenset[Coord]:
    row, col = position
    return frozenset(
        (r, c)
        for r in range(row - 1, row + 2)
        for c in range(col - 1, col + 2)
        if board.in_bounds(r, c)
    )


def _known_clear(board: BoardState, cell: Coord, origin: Coord) -> bool:
    if not board.in_bounds(*cell):
        return False
    if not board.in_vision(*cell) or cell not in board.visited_vision:
        return False
    if cell in board.obstacles or cell in board.trails:
        return False
    if board.opp is not None and cell == board.opp:
        return False
    if board.placed is not None and cell == board.placed.pos:
        return False
    # Placement leaves the agent on the bomb tile. Re-entering it is not
    # treated as an escape square.
    return cell != origin


def _known_escape_distance(
    board: BoardState, origin: Coord, blast: frozenset[Coord]
) -> int | None:
    """Shortest currently known-clear route from the bomb tile beyond its blast."""
    distances = {origin: 0}
    queue: deque[Coord] = deque([origin])
    while queue:
        current = queue.popleft()
        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            nxt = (current[0] + dr, current[1] + dc)
            if nxt in distances or not _known_clear(board, nxt, origin):
                continue
            next_distance = distances[current] + 1
            if nxt not in blast:
                return next_distance
            distances[nxt] = next_distance
            queue.append(nxt)
    return None


def _possible_escape_uses_unknown(
    board: BoardState, origin: Coord, blast: frozenset[Coord]
) -> bool:
    """Check whether an escape is geometrically possible only via unknown cells.

    Unknown cells are used only to distinguish uncertainty from a known dead
    end; this function never reports such a route as known or safe.
    """
    visited = {origin}
    queue: deque[Coord] = deque([origin])
    while queue:
        current = queue.popleft()
        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            nxt = (current[0] + dr, current[1] + dc)
            if nxt in visited or not board.in_bounds(*nxt):
                continue
            if nxt in board.obstacles or nxt == origin:
                continue
            if board.opp is not None and nxt == board.opp:
                continue
            currently_known = (
                board.in_vision(*nxt)
                and nxt in board.visited_vision
                and nxt not in board.trails
                and (board.placed is None or nxt != board.placed.pos)
            )
            currently_blocked = (
                board.in_vision(*nxt)
                and nxt in board.visited_vision
                and (nxt in board.trails or (board.placed is not None and nxt == board.placed.pos))
            )
            if currently_blocked:
                continue
            if nxt not in blast:
                if not currently_known:
                    return True
                # A known-clear route would have been found in the first BFS.
                continue
            visited.add(nxt)
            queue.append(nxt)
    return False
