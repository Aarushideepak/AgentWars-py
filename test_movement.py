"""Focused tests for movement legality, territory, and survival scoring."""

from __future__ import annotations

import unittest

from client.board import BoardState
from client.types import DIRECTIONS, PlacedBomb, TurnState
from movement import (
    CellKnowledge,
    MovementMemory,
    analyze_territory,
    choose_move,
    classify_cell,
    evaluate_moves,
    update_movement_memory,
)
from play import on_turn


def make_board(
    pos: tuple[int, int] = (4, 4),
    *,
    opp: tuple[int, int] | None = None,
    obstacles: set[tuple[int, int]] | None = None,
) -> BoardState:
    board = BoardState(
        pos=pos,
        opp=opp,
        opp_last_seen=opp,
        obstacles=set(obstacles or ()),
    )
    board.mark_vision(pos)
    return board


class MovementTests(unittest.TestCase):
    def make_turn_state(self, board: BoardState) -> TurnState:
        return TurnState(
            t=1,
            pos=board.pos,
            opp=board.opp,
            trails=list(board.trails),
            pickup=False,
            has_bomb=False,
            placed=board.placed,
            strikes=0,
            deadline_ms=0,
            board=board,
        )

    def test_all_eight_directions_and_board_boundaries(self) -> None:
        center = make_board()
        self.assertEqual(len(center.legal_moves()), len(DIRECTIONS))
        center_evaluations = evaluate_moves(center)
        self.assertEqual(
            {evaluation.direction for evaluation in center_evaluations},
            set(DIRECTIONS),
        )
        chosen = choose_move(center)
        self.assertEqual(chosen, choose_move(center))

        corner = make_board((0, 0))
        corner_evaluations = evaluate_moves(corner)
        self.assertEqual(
            {evaluation.direction for evaluation in corner_evaluations},
            {"E", "SE", "S"},
        )

    def test_obstacles_trails_and_placed_bomb_block_destinations(self) -> None:
        board = make_board(obstacles={(3, 4)})
        board.trails.add((4, 5))
        board.placed = PlacedBomb(pos=(5, 4), pt=2)

        destinations = {evaluation.destination for evaluation in evaluate_moves(board)}
        self.assertNotIn((3, 4), destinations)
        self.assertNotIn((4, 5), destinations)
        self.assertNotIn((5, 4), destinations)

    def test_imminent_blast_is_avoided_using_turn_timing(self) -> None:
        board = make_board()
        board.turn = 3
        board.placed = PlacedBomb(pos=(4, 6), pt=1, cd=2)
        evaluations = {evaluation.direction: evaluation for evaluation in evaluate_moves(board)}

        self.assertTrue(evaluations["E"].blast_danger)
        self.assertFalse(evaluations["W"].blast_danger)
        self.assertNotEqual(choose_move(board), "E")

        hidden_countdown = make_board()
        hidden_countdown.turn = 2
        hidden_countdown.placed = PlacedBomb(pos=(4, 6), pt=1)
        self.assertFalse(
            next(e for e in evaluate_moves(hidden_countdown) if e.direction == "E").blast_danger
        )

        trapped = make_board(obstacles={(3, 4), (5, 4)})
        trapped.turn = 3
        trapped.placed = PlacedBomb(pos=(4, 6), pt=1, cd=2)
        self.assertTrue(
            next(e for e in evaluate_moves(trapped) if e.direction == "E").blast_danger
        )

    def test_territory_flood_fill_counts_known_open_and_unknown_frontier(self) -> None:
        board = make_board()
        board.obstacles.update(
            {
                (3, 3),
                (3, 4),
                (3, 5),
                (4, 3),
                (4, 5),
                (5, 3),
                (5, 4),
                (5, 5),
            }
        )

        estimate = analyze_territory(board, (4, 4))
        self.assertEqual(estimate.known_cells, 1)
        self.assertEqual(estimate.unknown_frontier, 0)

        open_board = make_board()
        open_estimate = analyze_territory(open_board, (4, 4))
        self.assertGreater(open_estimate.known_cells, estimate.known_cells)
        self.assertGreater(open_estimate.unknown_frontier, 0)

    def test_known_empty_unknown_and_remembered_trail_are_distinct(self) -> None:
        board = make_board()
        self.assertEqual(classify_cell(board, (4, 5)), CellKnowledge.KNOWN_EMPTY)
        self.assertEqual(classify_cell(board, (4, 8)), CellKnowledge.UNKNOWN)

        board.visited_vision.add((4, 8))
        self.assertEqual(classify_cell(board, (4, 8)), CellKnowledge.REMEMBERED_EMPTY)

        board.trails.add((4, 8))
        self.assertEqual(classify_cell(board, (4, 8)), CellKnowledge.REMEMBERED_BLOCKED)

    def test_opponent_visibility_and_shared_destination_collision_risk(self) -> None:
        visible = make_board(opp=(4, 6))
        evaluations = {evaluation.direction: evaluation for evaluation in evaluate_moves(visible)}
        self.assertTrue(evaluations["E"].collision_risk)
        self.assertNotIn("E", [choose_move(visible)])
        occupied = make_board(opp=(3, 4))
        self.assertNotIn(
            (3, 4),
            {evaluation.destination for evaluation in evaluate_moves(occupied)},
        )

        hidden = make_board()
        hidden.opp_last_seen = (4, 8)
        self.assertFalse(any(e.collision_risk for e in evaluate_moves(hidden)))
        self.assertIn((4, 5), {e.destination for e in evaluate_moves(hidden)})

    def test_disappeared_bomb_clears_remembered_trails_not_obstacles(self) -> None:
        board = make_board(obstacles={(3, 3)})
        board.trails.update({(4, 5), (5, 5), (8, 8)})
        memory = MovementMemory(previous_bomb=((4, 4), 2))
        update_movement_memory(board, memory)

        self.assertNotIn((4, 5), board.trails)
        self.assertNotIn((5, 5), board.trails)
        self.assertIn((8, 8), board.trails)
        self.assertIn((3, 3), board.obstacles)
        self.assertIsNone(memory.previous_bomb)

    def test_unknown_and_stale_empty_cells_are_frontiers_not_passable(self) -> None:
        board = make_board((0, 0))
        board.visited_vision.discard((5, 5))
        estimate = analyze_territory(board, (0, 0))

        self.assertGreater(estimate.unknown_frontier, 0)
        self.assertLessEqual(estimate.known_cells, 25)
        board.visited_vision.add((5, 5))
        self.assertEqual(classify_cell(board, (5, 5)), CellKnowledge.REMEMBERED_EMPTY)
        self.assertLessEqual(analyze_territory(board, (0, 0)).known_cells, 25)

    def test_dead_end_and_multiple_escape_routes_are_evaluated(self) -> None:
        board = make_board(
            obstacles={
                (3, 3),
                (3, 5),
                (4, 3),
                (4, 5),
                (2, 3),
                (2, 4),
                (2, 5),
            }
        )
        north = next(e for e in evaluate_moves(board) if e.direction == "N")
        self.assertEqual(north.safe_exits, 0)
        self.assertNotEqual(choose_move(board), "N")

        open_board = make_board()
        east = next(e for e in evaluate_moves(open_board) if e.direction == "E")
        self.assertGreaterEqual(east.safe_exits, 2)

    def test_no_legal_move_returns_none(self) -> None:
        pos = (4, 4)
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
        board = make_board(pos, obstacles=blocked)
        self.assertIsNone(choose_move(board))
        with self.assertRaises(RuntimeError):
            on_turn(self.make_turn_state(board), {}, {})

    def test_selector_is_deterministic_and_returns_a_legal_move(self) -> None:
        board = make_board(obstacles={(3, 4), (5, 4)})
        chosen = choose_move(board)
        self.assertEqual(chosen, choose_move(board))
        self.assertIn(chosen, {evaluation.direction for evaluation in evaluate_moves(board)})

        action = on_turn(self.make_turn_state(board), {}, {})
        self.assertEqual(action.kind, "MOVE")
        self.assertIn(action.dir, {evaluation.direction for evaluation in evaluate_moves(board)})


if __name__ == "__main__":
    unittest.main()
