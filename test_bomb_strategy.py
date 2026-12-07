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

    def test_visible_opponent_inside_blast_is_reported_without_prediction(self) -> None:
        assessment = assess_bomb_placement(make_state(opp=(4, 5)))

        self.assertTrue(assessment.opponent_visible)
        self.assertTrue(assessment.opponent_visible_inside_blast)
        self.assertEqual(assessment.recommendation, "uncertain")
        self.assertIn("future_position_unknown", assessment.reason)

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

    def test_known_route_is_not_certified_with_undocumented_timing(self) -> None:
        assessment = assess_bomb_placement(make_state())

        self.assertTrue(assessment.known_escape_route_exists)
        self.assertFalse(assessment.countdown_timing_sufficiently_understood)
        self.assertEqual(assessment.recommendation, "uncertain")
        self.assertEqual(assessment.reason, "countdown_timing_undocumented")
        self.assertEqual(len(assessment.blast_area), 9)


if __name__ == "__main__":
    unittest.main()
