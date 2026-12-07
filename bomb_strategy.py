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
    """Assess owner escape safety and tactical opportunity; does not choose an action."""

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
    escape_path: tuple[Coord, ...] | None
    countdown_values: tuple[int, ...]
    countdown_timing_sufficiently_understood: bool
    safe_countdowns: tuple[int, ...]
    countdown_paths: tuple[tuple[int, tuple[Coord, ...]], ...]
    recommended_countdown: int | None
    opponent_trapped_countdowns: tuple[int, ...]
    opponent_possible_positions_by_turn: tuple[frozenset[Coord], ...]
    recommendation: Recommendation
    reason: str


def assess_bomb_placement(state: TurnState) -> BombPlacementAssessment:
    """Assess placement safety using the documented post-movement countdown."""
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
        escape_path = None
    else:
        escape_path = _known_escape_path(board, position, blast)
        if escape_path is not None:
            escape_status = "known"
        elif _possible_escape_uses_unknown(board, position, blast):
            escape_status = "uncertain"
        else:
            escape_status = "unavailable"

    path_distance = len(escape_path) - 1 if escape_path is not None else None
    # Rules PDF page 6: countdown turns each allow movement before the blast.
    countdown_paths = tuple(
        (countdown, path)
        for countdown in BOMB_COUNTDOWNS
        if position == board.pos
        and (
            path := _known_escape_path_for_countdown(
                board,
                position,
                blast,
                countdown,
            )
        )
        is not None
    )
    safe_countdowns = tuple(countdown for countdown, _ in countdown_paths)
    if opponent_inside and opponent is not None:
        opponent_possible_positions_by_turn, opponent_trapped_countdowns = (
            _opponent_projection(
                board,
                opponent,
                position,
                blast,
            )
        )
    else:
        opponent_possible_positions_by_turn = ()
        opponent_trapped_countdowns = ()

    if not has_bomb:
        recommendation: Recommendation = "unsafe"
        reason = "no_bomb_available"
    elif another_active:
        recommendation = "unsafe"
        reason = "another_bomb_already_active"
    elif escape_status == "unavailable":
        recommendation = "unsafe"
        reason = "no_escape_route"
    elif not safe_countdowns and escape_status == "known":
        recommendation = "unsafe"
        reason = "escape_route_too_long_for_countdown"
    else:
        # "safe_to_consider" certifies only our route, not a guaranteed hit.
        recommendation = "uncertain"
        if escape_status == "uncertain":
            reason = "escape_route_depends_on_unknown_cells"
        else:
            recommendation = "safe_to_consider"
            reason = "known_escape_before_blast"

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
        escape_path=tuple(escape_path) if escape_path is not None else None,
        countdown_values=tuple(BOMB_COUNTDOWNS),
        countdown_timing_sufficiently_understood=True,
        safe_countdowns=safe_countdowns,
        countdown_paths=countdown_paths,
        recommended_countdown=min(safe_countdowns) if safe_countdowns else None,
        opponent_trapped_countdowns=opponent_trapped_countdowns,
        opponent_possible_positions_by_turn=opponent_possible_positions_by_turn,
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


def _known_escape_path(
    board: BoardState, origin: Coord, blast: frozenset[Coord]
) -> list[Coord] | None:
    """Shortest currently known-clear route from the bomb tile beyond its blast."""
    previous: dict[Coord, Coord | None] = {origin: None}
    queue: deque[Coord] = deque([origin])
    while queue:
        current = queue.popleft()
        for direction in DIRECTIONS:
            dr, dc = DIR_DELTAS[direction]
            nxt = (current[0] + dr, current[1] + dc)
            if nxt in previous or not _known_clear(board, nxt, origin):
                continue
            if nxt not in blast:
                previous[nxt] = current
                return _reconstruct(previous, nxt)
            previous[nxt] = current
            queue.append(nxt)
    return None


def _known_escape_path_for_countdown(
    board: BoardState,
    origin: Coord,
    blast: frozenset[Coord],
    countdown: int,
) -> tuple[Coord, ...] | None:
    """Find a known-clear, non-repeating route with one move per countdown turn."""
    states: list[tuple[Coord, tuple[Coord, ...], frozenset[Coord]]] = [
        (origin, (origin,), frozenset({origin}))
    ]
    for step in range(1, countdown + 1):
        next_states: list[tuple[Coord, tuple[Coord, ...], frozenset[Coord]]] = []
        seen: set[tuple[Coord, frozenset[Coord]]] = set()
        for current, path, visited in states:
            for direction in DIRECTIONS:
                dr, dc = DIR_DELTAS[direction]
                destination = (current[0] + dr, current[1] + dc)
                if destination in visited or not _known_clear(board, destination, origin):
                    continue
                if current not in blast and destination in blast:
                    continue
                if step == countdown and destination in blast:
                    continue
                next_visited = visited | frozenset({destination})
                key = (destination, next_visited)
                if key in seen:
                    continue
                seen.add(key)
                next_states.append(
                    (destination, path + (destination,), next_visited)
                )
        if not next_states:
            return None
        states = next_states
    return states[0][1] if states else None


def _reconstruct(
    previous: dict[Coord, Coord | None], destination: Coord
) -> list[Coord]:
    path: list[Coord] = []
    cursor: Coord | None = destination
    while cursor is not None:
        path.append(cursor)
        cursor = previous[cursor]
    path.reverse()
    return path


def _opponent_projection(
    board: BoardState,
    start: Coord,
    bomb_position: Coord,
    blast: frozenset[Coord],
    max_countdown: int = max(BOMB_COUNTDOWNS),
) -> tuple[tuple[frozenset[Coord], ...], tuple[int, ...]]:
    """Project possible opponent destinations without assuming unknown cells blocked."""
    states: set[tuple[Coord, frozenset[Coord]]] = {
        (start, frozenset({start}))
    }
    positions_by_turn: list[frozenset[Coord]] = []
    escape_step: int | None = None
    no_moves_step: int | None = None
    for step in range(1, max_countdown + 1):
        next_states: set[tuple[Coord, frozenset[Coord]]] = set()
        destinations: set[Coord] = set()
        for position, path_cells in states:
            for direction in DIRECTIONS:
                dr, dc = DIR_DELTAS[direction]
                destination = (position[0] + dr, position[1] + dc)
                if not board.in_bounds(*destination):
                    continue
                if destination in board.obstacles or destination == bomb_position:
                    continue
                if destination in path_cells:
                    continue
                if (
                    destination in board.trails
                    and board.in_vision(*destination)
                ):
                    continue
                destinations.add(destination)
                if destination not in blast:
                    escape_step = step
                    continue
                next_states.add(
                    (destination, path_cells | frozenset({destination}))
                )
        if not destinations:
            no_moves_step = step
            break
        positions_by_turn.append(frozenset(destinations))
        if escape_step is not None:
            break
        if not next_states:
            no_moves_step = step + 1
            break
        states = next_states

    trapped_countdowns = tuple(
        countdown
        for countdown in BOMB_COUNTDOWNS
        if countdown <= len(positions_by_turn)
        and (escape_step is None or escape_step > countdown)
        and (no_moves_step is None or no_moves_step > countdown)
    )
    return tuple(positions_by_turn), trapped_countdowns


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
