"""Coordinate survival, opponent, pickup, and bomb-placement strategies."""

from __future__ import annotations

from typing import Any

from client import Action, Coord, Direction, TurnState, move, place_bomb

from bomb_pickup import (
    PickupAssessment,
    assess_bomb_pickup,
    choose_bomb_pickup_move,
)
from bomb_strategy import BombPlacementAssessment, assess_bomb_placement
from movement import (
    MovementMemory,
    MoveEvaluation,
    choose_move,
    evaluate_moves,
    update_movement_memory,
)
from opponent_strategy import OpponentAssessment, assess_opponent


def choose_action(
    state: TurnState, match_state: dict[str, Any]
) -> Action:
    """Choose one action, keeping survival ahead of optional bomb objectives."""
    memory = match_state.setdefault("movement_memory", MovementMemory())
    if not isinstance(memory, MovementMemory):
        raise TypeError("match_state['movement_memory'] must be MovementMemory")
    update_movement_memory(state.board, memory)

    opponent = assess_opponent(state)
    opponent_risk_cells = frozenset(
        candidate.destination
        for candidate in opponent.candidate_moves
        if candidate.status != "blocked"
    )
    survival_direction = choose_move(
        state.board,
        opponent_risk_cells=opponent_risk_cells,
    )
    if survival_direction is None:
        raise RuntimeError("on_turn called without any legal normal move")

    if state.has_bomb:
        bomb_assessment = assess_bomb_placement(state)
        countdown = _safe_tactical_countdown(
            bomb_assessment,
            opponent_risk_cells,
        )
        if countdown is not None:
            return place_bomb(countdown)

    if state.pickup and not state.has_bomb:
        pickup_assessment = assess_bomb_pickup(state)
        pickup_candidate = choose_bomb_pickup_move(
            state,
            assessment=pickup_assessment,
        )
        if (
            pickup_candidate is not None
            and pickup_candidate == pickup_assessment.direction
            and _pickup_preserves_survival(
                state,
                pickup_candidate,
                survival_direction,
                opponent,
                opponent_risk_cells,
                pickup_assessment,
            )
        ):
            return move(pickup_candidate)

    return move(survival_direction)


def _safe_tactical_countdown(
    assessment: BombPlacementAssessment,
    opponent_risk_cells: frozenset[Coord],
) -> int | None:
    if assessment.recommendation != "safe_to_consider":
        return None
    safe_countdowns = assessment.safe_countdowns
    trapped_countdowns = assessment.opponent_trapped_countdowns
    countdown_paths = dict(assessment.countdown_paths)
    candidates = sorted(set(safe_countdowns) & set(trapped_countdowns))
    for countdown in candidates:
        path = countdown_paths.get(countdown)
        if path is None or len(path) != countdown + 1:
            continue
        if path[1] in opponent_risk_cells:
            continue
        if any(
            path[step] in assessment.opponent_possible_positions_by_turn[step - 1]
            for step in range(1, countdown + 1)
            if step <= len(assessment.opponent_possible_positions_by_turn)
        ):
            continue
        return countdown
    return None


def _pickup_preserves_survival(
    state: TurnState,
    candidate: Direction,
    survival_direction: Direction,
    opponent: OpponentAssessment,
    opponent_risk_cells: frozenset[Coord],
    pickup: PickupAssessment,
) -> bool:
    board = state.board
    if candidate not in board.legal_moves():
        return False
    destination = board.simulate_move(candidate)
    if destination is None:
        return False
    if board.placed is not None and destination == board.placed.pos:
        return False
    if candidate != survival_direction or destination in opponent_risk_cells:
        return False

    evaluations = {
        evaluation.destination: evaluation
        for evaluation in evaluate_moves(
            board,
            opponent_risk_cells=opponent_risk_cells,
        )
    }
    evaluation: MoveEvaluation | None = evaluations.get(destination)
    if (
        evaluation is None
        or evaluation.blast_danger
        or evaluation.collision_risk
        or evaluation.safe_exits == 0
    ):
        return False

    own_distance = pickup.path_distance
    if own_distance is None:
        return False
    if opponent.opponent_visible:
        if opponent.known_clear_path_distance is not None:
            if opponent.known_clear_path_distance <= own_distance:
                return False
        elif (
            opponent.geometric_distance_to_centre is not None
            and opponent.geometric_distance_to_centre <= own_distance
        ):
            return False
    return True
