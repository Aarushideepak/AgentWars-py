"""Focused tests for conservative bomb-placement assessment."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from client import BOMB_COUNTDOWNS, BoardState, PlacedBomb
from bomb_strategy import assess_bomb_placement


def make_state(
    *,
    has_bomb: bool = True,
    pos: tuple[int, int] = (4, 4),
    opp: tuple[int, int] | None = None,
    placed: PlacedBomb | None = None,
    unknown_vision: bool = False,
    obstacles: set[tuple[int, int]] | None = None,
) -> SimpleNamespace:
    board = BoardState(
        pos=pos,
        opp=opp,
        placed=placed,
        obstacles=obstacles or set(),
    )
    board.mark_vision(pos)
    if unknown_vision:
        board.visited_vision = {pos}
    if placed is not None:
        board.placed = placed
    return SimpleNamespace(
        pos=pos,
        opp=opp,
        has_bomb=has_bomb,
        placed=placed,
        board=board,
    )


class AssessBombPlacementTests(unittest.TestCase):
    def test_no_bomb_available_is_unsafe(self) -> None:
        assessment = assess_bomb_placement(make_state(has_bomb=False))

        self.assertFalse(assessment.has_bomb)
        self.assertEqual(assessment.recommendation, "unsafe")
        self.assertEqual(assessment.reason, "no_bomb_available")
        self.assertEqual(assessment.countdown_values, BOMB_COUNTDOWNS)

    def test_another_active_bomb_is_unsafe(self) -> None:
        placed = PlacedBomb(pos=(2, 2), pt=1, cd=3)
        assessment = assess_bomb_placement(make_state(placed=placed))

        self.assertTrue(assessment.another_bomb_active)
        self.assertEqual(assessment.recommendation, "unsafe")
        self.assertEqual(assessment.reason, "another_bomb_already_active")

    def test_visible_opponent_inside_blast_is_not_assumed_trapped(self) -> None:
        assessment = assess_bomb_placement(make_state(opp=(4, 5)))

        self.assertTrue(assessment.opponent_visible)
        self.assertTrue(assessment.opponent_visible_inside_blast)
        self.assertEqual(assessment.opponent_trapped_countdowns, ())
        self.assertEqual(assessment.recommendation, "safe_to_consider")

    def test_escape_route_unavailable(self) -> None:
        blocked_ring = {
            (row, col)
            for row in range(3, 6)
            for col in range(3, 6)
            if (row, col) != (4, 4)
        }
        assessment = assess_bomb_placement(
            make_state(obstacles=blocked_ring)
        )

        self.assertFalse(assessment.known_escape_route_exists)
        self.assertEqual(assessment.escape_status, "unavailable")
        self.assertEqual(assessment.recommendation, "unsafe")

    def test_escape_that_depends_on_unknown_cells_is_uncertain(self) -> None:
        assessment = assess_bomb_placement(make_state(unknown_vision=True))

        self.assertFalse(assessment.known_escape_route_exists)
        self.assertTrue(assessment.escape_route_uncertain)
        self.assertEqual(assessment.escape_status, "uncertain")
        self.assertEqual(assessment.recommendation, "uncertain")

    def test_known_route_uses_official_countdown_and_movement_order(self) -> None:
        assessment = assess_bomb_placement(make_state())

        self.assertTrue(assessment.known_escape_route_exists)
        self.assertTrue(assessment.countdown_timing_sufficiently_understood)
        self.assertEqual(assessment.escape_path_distance, 2)
        self.assertEqual(assessment.safe_countdowns, BOMB_COUNTDOWNS)
        self.assertEqual(assessment.recommended_countdown, 2)
        self.assertEqual(assessment.recommendation, "safe_to_consider")
        self.assertEqual(assessment.reason, "known_escape_before_blast")
        self.assertEqual(len(assessment.blast_area), 9)
        paths = dict(assessment.countdown_paths)
        for countdown in assessment.safe_countdowns:
            path = paths[countdown]
            self.assertEqual(len(path), countdown + 1)
            self.assertEqual(len(set(path)), len(path))
            self.assertNotIn(path[-1], assessment.blast_area)

    def test_opponent_is_only_considered_trapped_when_all_exit_routes_are_blocked(self) -> None:
        obstacles = {
            (row, col)
            for row in range(2, 7)
            for col in range(2, 7)
            if max(abs(row - 4), abs(col - 4)) == 2 and (row, col) != (4, 6)
        }
        obstacles.update({(5, 4), (3, 5), (5, 5)})

        assessment = assess_bomb_placement(
            make_state(pos=(4, 4), opp=(4, 3), obstacles=obstacles)
        )

        self.assertEqual(assessment.escape_path, ((4, 4), (4, 5), (4, 6)))
        self.assertIn(2, assessment.safe_countdowns)
        self.assertIn(2, assessment.opponent_trapped_countdowns)


if __name__ == "__main__":
    unittest.main()
