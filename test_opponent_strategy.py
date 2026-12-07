"""Focused tests for opponent visibility and conservative cell estimates."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from client import BoardState, PlacedBomb
from opponent_strategy import assess_opponent


def make_state(
    *,
    pos: tuple[int, int],
    opp: tuple[int, int] | None,
    last_seen: tuple[int, int] | None,
    pickup: bool = False,
    obstacles: set[tuple[int, int]] | None = None,
    trails: set[tuple[int, int]] | None = None,
    placed: PlacedBomb | None = None,
) -> SimpleNamespace:
    board = BoardState(
        pos=pos,
        opp=opp,
        opp_last_seen=last_seen,
        obstacles=obstacles or set(),
        trails=trails or set(),
        placed=placed,
    )
    board.mark_vision(pos)
    return SimpleNamespace(board=board, pos=pos, pickup=pickup)


class AssessOpponentTests(unittest.TestCase):
    def test_visible_opponent_and_known_clear_path(self) -> None:
        state = make_state(
            pos=(3, 5), opp=(3, 3), last_seen=(3, 3), pickup=True
        )

        assessment = assess_opponent(state)

        self.assertTrue(assessment.opponent_visible)
        self.assertEqual(assessment.opponent_position, (3, 3))
        self.assertFalse(assessment.last_seen_is_historical)
        self.assertEqual(assessment.geometric_distance_to_centre, 1)
        self.assertEqual(assessment.known_clear_path_distance, 1)
        self.assertTrue(assessment.pickup_available)
        self.assertEqual(assessment.threat_classification, "visible_not_adjacent")
        self.assertFalse(assessment.threat_is_uncertain)
        self.assertEqual(len(assessment.candidate_moves), 8)
        east = next(c for c in assessment.candidate_moves if c.direction == "E")
        self.assertEqual(east.status, "known_clear")

    def test_hidden_opponent_last_seen_is_historical(self) -> None:
        state = make_state(
            pos=(7, 7), opp=None, last_seen=(3, 3), pickup=False
        )

        assessment = assess_opponent(state)

        self.assertFalse(assessment.opponent_visible)
        self.assertIsNone(assessment.opponent_position)
        self.assertEqual(assessment.last_seen_position, (3, 3))
        self.assertTrue(assessment.last_seen_is_historical)
        self.assertEqual(assessment.last_seen_distance_to_centre, 1)
        self.assertIsNone(assessment.geometric_distance_to_centre)
        self.assertIsNone(assessment.known_clear_path_distance)
        self.assertEqual(assessment.candidate_moves, ())
        self.assertEqual(assessment.threat_classification, "hidden_uncertain")
        self.assertTrue(assessment.threat_is_uncertain)

    def test_visible_candidates_mark_blocked_and_hidden_cells(self) -> None:
        state = make_state(
            pos=(5, 5),
            opp=(3, 3),
            last_seen=(3, 3),
            obstacles={(3, 4)},
            trails={(4, 4)},
        )

        assessment = assess_opponent(state)
        candidates = {c.direction: c for c in assessment.candidate_moves}

        self.assertEqual(candidates["E"].status, "blocked")
        self.assertEqual(candidates["E"].reason, "known_obstacle")
        self.assertEqual(candidates["SE"].status, "blocked")
        self.assertEqual(candidates["SE"].reason, "currently_observed_trail")
        self.assertEqual(candidates["N"].status, "uncertain")
        self.assertEqual(candidates["N"].reason, "outside_current_vision")
        self.assertIsNone(assessment.known_clear_path_distance)

    def test_active_bomb_square_is_blocked_for_opponent_candidates(self) -> None:
        state = make_state(
            pos=(5, 5),
            opp=(3, 3),
            last_seen=(3, 3),
            placed=PlacedBomb(pos=(3, 4), pt=2, cd=3),
        )

        assessment = assess_opponent(state)
        east = next(c for c in assessment.candidate_moves if c.direction == "E")

        self.assertEqual(east.destination, (3, 4))
        self.assertEqual(east.status, "blocked")
        self.assertEqual(east.reason, "active_placed_bomb")


if __name__ == "__main__":
    unittest.main()
