"""Deterministic, fog-aware movement and survival planning."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

from client.board import BoardState
from client.types import Coord, Direction, DIR_DELTAS, DIRECTIONS


class CellKnowledge(Enum):
    OUT_OF_BOUNDS = auto()
    KNOWN_OBSTACLE = auto()
    REMEMBERED_BLOCKED = auto()
    ACTIVE_BOMB = auto()
    VISIBLE_OPPONENT = auto()
    KNOWN_EMPTY = auto()
    REMEMBERED_EMPTY = auto()
    UNKNOWN = auto()


@dataclass(frozen=True, slots=True)
class TerritoryEstimate:
    known_cells: int
    unknown_frontier: int


@dataclass(frozen=True, slots=True)
class MoveEvaluation:
    direction: Direction
    destination: Coord
    safe_exits: int
    blast_danger: bool
    collision_risk: bool
    known_cells: int
    unknown_frontier: int


@dataclass(slots=True)
class MovementMemory:
    previous_bomb: tuple[Coord, int] | None = None


@dataclass(frozen=True, slots=True)
class _SearchState:
    pos: Coord
    trails: frozenset[Coord]
    path: tuple[Coord, ...]
    minimum_exits: int
    total_exits: int
    known_cells: int
    frontier: int
    opponent_risk: int


def classify_cell(board: BoardState, coord: Coord) -> CellKnowledge:
    row, col = coord
    if not board.in_bounds(row, col):
        return CellKnowledge.OUT_OF_BOUNDS
    if coord in board.obstacles:
        return CellKnowledge.KNOWN_OBSTACLE
    if coord in board.trails:
        return CellKnowledge.REMEMBERED_BLOCKED
    if board.placed is not None and coord == board.placed.pos:
        return CellKnowledge.ACTIVE_BOMB
    if board.opp is not None and coord == board.opp:
        return CellKnowledge.VISIBLE_OPPONENT
    if board.in_vision(row, col):
        return CellKnowledge.KNOWN_EMPTY
    if coord in board.visited_vision:
        return CellKnowledge.REMEMBERED_EMPTY
    return CellKnowledge.UNKNOWN


def update_movement_memory(board: BoardState, memory: MovementMemory) -> None:
    """Forget trails in a bomb's blast when that previously seen bomb disappears."""
    current = None
    if board.placed is not None:
        current = (board.placed.pos, board.placed.pt)

    previous = memory.previous_bomb
    if previous is not None and previous != current:
        (row, col), _ = previous
        board.trails.difference_update(
            (row + dr, col + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if board.in_bounds(row + dr, col + dc)
        )

    memory.previous_bomb = current


def _bomb_explosion_turn(board: BoardState) -> int | None:
    if board.placed is None or board.placed.cd is None:
        return None
    return board.placed.pt + board.placed.cd


def _in_blast(center: Coord, coord: Coord) -> bool:
    return abs(center[0] - coord[0]) <= 1 and abs(center[1] - coord[1]) <= 1


def _can_enter(
    board: BoardState,
    coord: Coord,
    trails: frozenset[Coord] | set[Coord],
    *,
    bomb_active: bool,
    block_opponent: bool,
) -> bool:
    row, col = coord
    if not board.in_bounds(row, col) or not board.in_vision(row, col):
        return False
    if coord in board.obstacles or coord in trails:
        return False
    if block_opponent and board.opp is not None and coord == board.opp:
        return False
    if (
        bomb_active
        and board.placed is not None
        and coord == board.placed.pos
    ):
        return False
    return True


def _neighbors(coord: Coord) -> tuple[tuple[Direction, Coord], ...]:
    row, col = coord
    return tuple(
        (direction, (row + dr, col + dc))
        for direction, (dr, dc) in DIR_DELTAS.items()
    )


def _exits(
    board: BoardState,
    pos: Coord,
    trails: frozenset[Coord] | set[Coord],
    *,
    bomb_active: bool,
    block_opponent: bool = False,
) -> list[tuple[Direction, Coord]]:
    return [
        (direction, destination)
        for direction, destination in _neighbors(pos)
        if _can_enter(
            board,
            destination,
            trails,
            bomb_active=bomb_active,
            block_opponent=block_opponent,
        )
    ]


def _territory(
    board: BoardState,
    start: Coord,
    trails: frozenset[Coord] | set[Coord],
    *,
    bomb_active: bool,
    block_opponent: bool = True,
) -> TerritoryEstimate:
    reached = {start}
    frontier: set[Coord] = set()
    queue = [start]

    while queue:
        pos = queue.pop()
        for _, neighbor in _neighbors(pos):
            knowledge = classify_cell(board, neighbor)
            if knowledge in (CellKnowledge.UNKNOWN, CellKnowledge.REMEMBERED_EMPTY):
                if neighbor not in trails and neighbor not in board.obstacles:
                    frontier.add(neighbor)
                continue
            if neighbor in reached:
                continue
            if _can_enter(
                board,
                neighbor,
                trails,
                bomb_active=bomb_active,
                block_opponent=block_opponent,
            ):
                reached.add(neighbor)
                queue.append(neighbor)

    return TerritoryEstimate(len(reached), len(frontier))


def analyze_territory(
    board: BoardState, start: Coord, trails: set[Coord] | None = None
) -> TerritoryEstimate:
    """Flood-fill currently known empty cells; unseen cells remain frontier only."""
    if trails is None:
        trails = board.trails
    return _territory(
        board,
        start,
        trails,
        bomb_active=board.placed is not None,
    )


def _opponent_distances(board: BoardState) -> dict[Coord, int]:
    """Estimate visible-region opponent reachability; never use its last-seen cell."""
    if board.opp is None:
        return {}
    distances = {board.opp: 0}
    queue = [board.opp]
    while queue:
        pos = queue.pop(0)
        distance = distances[pos]
        if distance >= 3:
            continue
        for _, neighbor in _neighbors(pos):
            if neighbor in distances or neighbor == board.pos:
                continue
            if not board.in_bounds(*neighbor) or not board.in_vision(*neighbor):
                continue
            if neighbor in board.obstacles or neighbor in board.trails:
                continue
            if board.placed is not None and neighbor == board.placed.pos:
                continue
            distances[neighbor] = distance + 1
            queue.append(neighbor)
    return distances


def _root_moves(board: BoardState) -> list[tuple[Direction, Coord]]:
    return [
        (direction, destination)
        for direction, destination in _neighbors(board.pos)
        if _can_enter(
            board,
            destination,
            board.trails,
            bomb_active=board.placed is not None,
            block_opponent=True,
        )
    ]


def evaluate_moves(
    board: BoardState,
    *,
    opponent_risk_cells: set[Coord] | frozenset[Coord] | None = None,
) -> list[MoveEvaluation]:
    opponent_distances = _opponent_distances(board)
    explosion_turn = _bomb_explosion_turn(board)
    evaluations = []
    for direction, destination in _root_moves(board):
        bomb_danger = (
            board.placed is not None
            and explosion_turn == board.turn
            and _in_blast(board.placed.pos, destination)
        )
        trails = set(board.trails)
        trails.add(board.pos)
        if board.opp is not None:
            trails.add(board.opp)
        if (
            board.placed is not None
            and explosion_turn == board.turn
            and not bomb_danger
        ):
            row, col = board.placed.pos
            trails.difference_update(
                (row + dr, col + dc)
                for dr in (-1, 0, 1)
                for dc in (-1, 0, 1)
                if board.in_bounds(row + dr, col + dc)
            )
        bomb_active = (
            board.placed is not None
            and (explosion_turn is None or board.turn < explosion_turn)
        )
        safe_exits = len(
            _exits(
                board,
                destination,
                trails,
                bomb_active=bomb_active,
            )
        )
        territory = _territory(
            board,
            destination,
            trails,
            bomb_active=bomb_active,
        )
        collision_risk = (
            destination in opponent_risk_cells
            if opponent_risk_cells is not None
            else (
                destination in opponent_distances
                and opponent_distances[destination] == 1
            )
        )
        evaluations.append(
            MoveEvaluation(
                direction=direction,
                destination=destination,
                safe_exits=safe_exits,
                blast_danger=bomb_danger,
                collision_risk=collision_risk,
                known_cells=territory.known_cells,
                unknown_frontier=territory.unknown_frontier,
            )
        )
    return evaluations


def _after_move(
    board: BoardState,
    state: _SearchState,
    destination: Coord,
    step: int,
    explosion_turn: int | None,
    opponent_distances: dict[Coord, int],
) -> _SearchState | None:
    current_turn = board.turn + step
    bomb = board.placed
    blast_now = (
        bomb is not None
        and explosion_turn is not None
        and current_turn == explosion_turn
    )
    if blast_now and _in_blast(bomb.pos, destination):
        return None

    trails = set(state.trails)
    trails.add(state.pos)
    if step == 0 and board.opp is not None:
        trails.add(board.opp)
    bomb_active = (
        bomb is not None
        and (explosion_turn is None or current_turn < explosion_turn)
    )
    if blast_now and bomb is not None:
        row, col = bomb.pos
        trails.difference_update(
            (row + dr, col + dc)
            for dr in (-1, 0, 1)
            for dc in (-1, 0, 1)
            if board.in_bounds(row + dr, col + dc)
        )

    exits = _exits(board, destination, trails, bomb_active=bomb_active)
    territory = _territory(
        board,
        destination,
        trails,
        bomb_active=bomb_active,
    )
    opponent_distance = opponent_distances.get(destination)
    risk = int(
        step > 0
        and opponent_distance is not None
        and opponent_distance <= step + 1
    )
    return _SearchState(
        pos=destination,
        trails=frozenset(trails),
        path=state.path + (destination,),
        minimum_exits=min(state.minimum_exits, len(exits)),
        total_exits=state.total_exits + len(exits),
        known_cells=territory.known_cells,
        frontier=territory.unknown_frontier,
        opponent_risk=state.opponent_risk + risk,
    )


def _search_state_rank(
    state: _SearchState,
) -> tuple[bool, int, int, int, int, int, tuple[Coord, ...]]:
    return (
        state.minimum_exits > 0,
        state.known_cells,
        state.minimum_exits,
        state.frontier,
        state.total_exits,
        -state.opponent_risk,
        state.path,
    )


def _search_root(
    board: BoardState,
    destination: Coord,
    *,
    horizon: int,
    beam_width: int,
    collision_risk: bool,
    opponent_distances: dict[Coord, int],
) -> tuple[int, _SearchState, TerritoryEstimate]:
    explosion_turn = _bomb_explosion_turn(board)
    initial = _SearchState(
        pos=board.pos,
        trails=frozenset(board.trails),
        path=(),
        minimum_exits=9,
        total_exits=0,
        known_cells=0,
        frontier=0,
        opponent_risk=int(collision_risk),
    )
    first = _after_move(
        board,
        initial,
        destination,
        0,
        explosion_turn,
        opponent_distances,
    )
    if first is None:
        territory = _territory(
            board,
            destination,
            board.trails,
            bomb_active=board.placed is not None,
        )
        terminal = _SearchState(
            pos=destination,
            trails=frozenset(board.trails),
            path=(destination,),
            minimum_exits=0,
            total_exits=0,
            known_cells=territory.known_cells,
            frontier=territory.unknown_frontier,
            opponent_risk=int(collision_risk),
        )
        return 0, terminal, territory

    # Each root move is explored independently so every legal first move survives pruning.
    beam = [first]
    reached_depth = 1
    for step in range(1, horizon):
        candidates: dict[tuple[Coord, frozenset[Coord]], _SearchState] = {}
        for state in beam:
            current_turn = board.turn + step - 1
            bomb_active = (
                board.placed is not None
                and (explosion_turn is None or current_turn <= explosion_turn)
            )
            for _, next_pos in _exits(
                board,
                state.pos,
                state.trails,
                bomb_active=bomb_active,
            ):
                next_state = _after_move(
                    board,
                    state,
                    next_pos,
                    step,
                    explosion_turn,
                    opponent_distances,
                )
                if next_state is None:
                    continue
                key = (next_state.pos, next_state.trails)
                previous = candidates.get(key)
                if (
                    previous is None
                    or _search_state_rank(next_state) > _search_state_rank(previous)
                ):
                    candidates[key] = next_state
        if not candidates:
            break
        beam = sorted(
            candidates.values(),
            key=_search_state_rank,
            reverse=True,
        )[:beam_width]
        reached_depth = step + 1

    best = max(
        beam,
        key=_search_state_rank,
    )
    final_turn = board.turn + reached_depth - 1
    bomb_active = (
        board.placed is not None
        and (explosion_turn is None or final_turn < explosion_turn)
    )
    territory = _territory(
        board,
        best.pos,
        best.trails,
        bomb_active=bomb_active,
    )
    return reached_depth, best, territory


def choose_move(
    board: BoardState,
    *,
    horizon: int = 4,
    beam_width: int = 32,
    opponent_risk_cells: set[Coord] | frozenset[Coord] | None = None,
) -> Direction | None:
    """Choose a legal, deterministic move using bounded trail-aware lookahead."""
    roots = _root_moves(board)
    if not roots:
        return None

    opponent_distances = _opponent_distances(board)
    evaluations = {
        item.destination: item
        for item in evaluate_moves(
            board,
            opponent_risk_cells=opponent_risk_cells,
        )
    }
    scored = []
    for direction, destination in roots:
        evaluation = evaluations[destination]
        depth, state, territory = _search_root(
            board,
            destination,
            horizon=max(1, horizon),
            beam_width=max(1, beam_width),
            collision_risk=evaluation.collision_risk,
            opponent_distances=opponent_distances,
        )
        scored.append(
            (
                (
                    depth,
                    state.minimum_exits > 0,
                    -state.opponent_risk,
                    territory.known_cells,
                    state.minimum_exits,
                    territory.unknown_frontier,
                    state.total_exits,
                    not evaluation.blast_danger,
                ),
                direction,
            )
        )

    return max(scored, key=lambda item: (item[0], -DIRECTIONS.index(item[1])))[1]
