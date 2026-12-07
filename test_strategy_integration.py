"""Integration tests for the play-level strategy coordinator."""

from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from client import Action, BoardState, PlacedBomb, TurnState
from bomb_strategy import assess_bomb_placement
from movement import MovementMemory
from opponent_strategy import assess_opponent
from play import on_turn
from strategy_coordinator import _safe_tactical_countdown, choose_action


def make_state(
    *,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    pickup: bool = False,
    has_bomb: bool = False,
    placed: PlacedBomb | None = None,
    obstacles: set[tuple[int, int]] | None = None,
    unknown_vision: bool = False,
    turn: int = 8,
) -> TurnState:
    board = BoardState(
        pos=pos,
        opp=opp,
        opp_last_seen=opp,
        obstacles=set(obstacles or ()),
        placed=placed,
        pickup=pickup,
        has_bomb=has_bomb,
        turn=turn,
    )
    board.mark_vision(pos)
    if unknown_vision:
        board.visited_vision = {pos}
    return TurnState(
        t=turn,
        pos=pos,
        opp=opp,
        trails=[],
        pickup=pickup,
        has_bomb=has_bomb,
        placed=placed,
        strikes=0,
        deadline_ms=0,
        board=board,
    )


class StrategyIntegrationTests(unittest.TestCase):
    def test_pickup_is_rejected_when_survival_planner_prefers_another_move(self) -> None:
        state = make_state(pos=(4, 3), pickup=True)

        with patch("strategy_coordinator.choose_move", return_value="N"):
            with patch(
                "strategy_coordinator.assess_opponent",
                wraps=assess_opponent,
            ) as assessment_mock:
                action = choose_action(state, {})
            assessment_mock.assert_called_once_with(state)

        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.dir, "N")

    def test_pickup_is_accepted_when_it_is_the_safe_survival_choice(self) -> None:
        state = make_state(pos=(4, 3), pickup=True)

        with patch("strategy_coordinator.choose_move", return_value="E"):
            action = choose_action(state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.dir, "E")

    def test_safe_bomb_placement_uses_countdown_movement_budget(self) -> None:
        obstacles = {
            (row, col)
            for row in range(2, 7)
            for col in range(2, 7)
            if max(abs(row - 4), abs(col - 4)) == 2 and (row, col) != (4, 6)
        }
        obstacles.update({(5, 4), (3, 5), (5, 5)})
        state = make_state(
            pos=(4, 4),
            opp=(4, 3),
            has_bomb=True,
            obstacles=obstacles,
        )

        action = choose_action(state, {})

        self.assertEqual(action.kind, "BOMB")
        self.assertEqual(action.cd, 2)

    def test_placement_is_rejected_if_a_later_escape_step_can_collide(self) -> None:
        obstacles = {
            (row, col)
            for row in range(2, 7)
            for col in range(2, 7)
            if max(abs(row - 4), abs(col - 4)) == 2 and (row, col) != (4, 6)
        }
        obstacles.update({(5, 4), (3, 5), (5, 5)})
        state = make_state(
            pos=(4, 4),
            opp=(4, 3),
            has_bomb=True,
            obstacles=obstacles,
        )
        assessment = assess_bomb_placement(state)
        path = dict(assessment.countdown_paths)[2]
        future_positions = (
            frozenset(),
            frozenset({path[2]}),
        )
        assessment = replace(
            assessment,
            opponent_possible_positions_by_turn=future_positions,
        )

        self.assertIsNone(_safe_tactical_countdown(assessment, frozenset()))

    def test_unsafe_placement_falls_back_to_survival_movement(self) -> None:
        pos = (4, 4)
        obstacles = {
            (row, col)
            for row in range(2, 7)
            for col in range(2, 7)
            if (row, col) not in {pos, (4, 5)}
        }
        state = make_state(has_bomb=True, obstacles=obstacles)

        action = choose_action(state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_unknown_cells_do_not_confirm_a_bomb_escape_route(self) -> None:
        state = make_state(has_bomb=True, unknown_vision=True)

        action = choose_action(state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertEqual(action.cd, None)

    def test_shared_destination_is_passed_as_opponent_collision_risk(self) -> None:
        state = make_state(pos=(4, 4), opp=(4, 6))
        assessment = assess_opponent(state)
        risk_cells = frozenset(
            candidate.destination
            for candidate in assessment.candidate_moves
            if candidate.status != "blocked"
        )
        self.assertIn((4, 5), risk_cells)

        action = choose_action(state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertNotEqual(action.dir, "E")

    def test_active_bomb_square_is_not_an_opponent_move_candidate(self) -> None:
        state = make_state(
            pos=(5, 5),
            opp=(3, 3),
            placed=PlacedBomb(pos=(3, 4), pt=7, cd=3),
        )
        assessment = assess_opponent(state)
        east = next(
            candidate
            for candidate in assessment.candidate_moves
            if candidate.direction == "E"
        )

        self.assertEqual(east.destination, (3, 4))
        self.assertEqual(east.status, "blocked")

    def test_not_carrying_a_bomb_returns_a_movement_action(self) -> None:
        action = choose_action(make_state(has_bomb=False), {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIsNotNone(action.dir)

    def test_placement_failure_uses_a_legal_movement_fallback(self) -> None:
        state = make_state(has_bomb=True, unknown_vision=True)

        action = choose_action(state, {})

        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, state.board.legal_moves())

    def test_each_action_is_one_serializable_client_action(self) -> None:
        states = (
            make_state(),
            make_state(pos=(4, 3), pickup=True),
            make_state(has_bomb=True),
        )
        for state in states:
            with self.subTest(has_bomb=state.has_bomb, pickup=state.pickup):
                action = on_turn(state, {"movement_memory": MovementMemory()}, {})
                self.assertIsInstance(action, Action)
                wire = action.to_wire(state.t)
                self.assertEqual(wire["op"], "act")
                self.assertEqual(wire["t"], state.t)
                self.assertEqual(
                    sum(key in wire for key in ("move", "act")),
                    1,
                )

    def test_no_legal_move_preserves_existing_exception_behavior(self) -> None:
        blocked = {
            (3, 4),
            (3, 5),
            (4, 5),
            (5, 5),
            (5, 4),
            (5, 3),
            (4, 3),
            (3, 3),
        }
        state = make_state(obstacles=blocked, has_bomb=True)

        with self.assertRaises(RuntimeError):
            choose_action(state, {})

    def test_identical_inputs_produce_deterministic_actions(self) -> None:
        state = make_state(pos=(4, 3), pickup=True)

        first = choose_action(state, {})
        second = choose_action(state, {})

        self.assertEqual(first, second)
