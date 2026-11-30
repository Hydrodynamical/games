"""Human data preserves history, outcome semantics, and chronological isolation."""
from copy import deepcopy
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "chess"))
try:
    import chess as reference
    HAS_CHESS = hasattr(reference, "Board")
except ImportError:
    HAS_CHESS = False
HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_CHESS and HAS_TORCH:
    import numpy as np
    import torch
    from scr.chess_engine import GameState
    from scr import human_data
    from scr.rl_interface import encode_gamestate, move_to_action


@unittest.skipUnless(HAS_CHESS and HAS_TORCH, "install requirements/human.txt for supervised data tests")
class HumanDataTests(unittest.TestCase):
    def record(self, index=0, target_color="w", result="1-0", moves="1. e4 e5 2. Nf3 Nc6"):
        white, black = ("Hikaru", "Opponent") if target_color == "w" else ("Opponent", "Hikaru")
        day = f"2026.01.{index + 1:02d}"
        return {"game_id": f"game-{index}", "url": f"https://www.chess.com/game/live/{index}",
                "end_time": int(datetime(2026, 1, index + 1, tzinfo=timezone.utc).timestamp()),
                "white": {"username": white}, "black": {"username": black},
                "target_color": target_color, "result": result,
                "termination": "resigned" if result != "1/2-1/2" else "agreed",
                "rules": "chess", "rated": True, "time_class": "blitz", "time_control": "180",
                "pgn": f'[Event "Live Chess"]\n[Date "{day}"]\n[White "{white}"]\n[Black "{black}"]\n[Result "{result}"]\n\n{moves} {result}\n'}

    def prepare(self, directory, records=None, shard_size=5):
        records = records if records is not None else [self.record(i, "b" if i % 2 else "w") for i in range(10)]
        source = Path(directory) / "source.jsonl"
        source.write_text("".join(json.dumps(record) + "\n" for record in records))
        output = Path(directory) / "prepared"
        return output, human_data.prepare_dataset(source, output, shard_size)

    def test_known_nonterminal_outcomes_and_player_only_policy(self):
        for color in ("w", "b"):
            record = human_data.parse_record(self.record(target_color=color))
            record["game_index"] = 9
            arrays = human_data.encode_record(record)
            self.assertEqual(arrays["values"].tolist(), [1, -1, 1, -1])
            self.assertEqual(arrays["policy_mask"].tolist(), [color == "w", color == "b"] * 2)
            self.assertEqual(arrays["game_indices"].tolist(), [9] * 4)
        draw = human_data.parse_record(self.record(result="1/2-1/2"))
        draw["game_index"] = 0
        self.assertEqual(human_data.encode_record(draw)["values"].tolist(), [0] * 4)

    def test_history_planes_and_underpromotion_actions_survive_encoding(self):
        repetition = self.record(moves="1. Nf3 Nf6 2. Ng1 Ng8 3. Nf3 Nf6")
        record = human_data.parse_record(repetition)
        record["game_index"] = 0
        arrays = human_data.encode_record(record)
        self.assertEqual(int(arrays["states"][0, 19, 0, 0]), 1)
        self.assertEqual(int(arrays["states"][4, 19, 0, 0]), 2)
        self.assertEqual(int(arrays["states"][4, 18, 0, 0]), 4)
        promotion = self.record(moves="1. a8=N")
        promotion["pgn"] = promotion["pgn"].replace('[Result "1-0"]', '[Result "1-0"]\n[SetUp "1"]\n[FEN "4k3/P7/8/8/8/8/8/4K3 w - - 0 1"]')
        # A knight-only ending is a rules-defined draw, so its recorded result
        # must be draw even if normal nonterminal resignations are accepted.
        promotion["result"] = "1/2-1/2"
        promotion["pgn"] = promotion["pgn"].replace('1-0', '1/2-1/2')
        normalized = human_data.parse_record(promotion)
        normalized["game_index"] = 0
        arrays = human_data.encode_record(normalized)
        gs = GameState.from_fen(normalized["initial_fen"])
        self.assertEqual(arrays["actions"].tolist(), [move_to_action(gs.parse_uci("a7a8n"))])
        self.assertGreaterEqual(int(arrays["actions"][0]), 4096)

    def test_bad_or_partial_pgn_and_metadata_are_rejected(self):
        examples = []
        unknown = self.record(); unknown["result"] = "*"; examples.append(unknown)
        incomplete = self.record(); incomplete["pgn"] = incomplete["pgn"].rsplit("1-0", 1)[0]; examples.append(incomplete)
        mismatch = self.record(); mismatch["white"] = "SomeoneElse"; examples.append(mismatch)
        multiple = self.record(); multiple["pgn"] += "\n" + self.record(1)["pgn"]; examples.append(multiple)
        variant = self.record(); variant["rules"] = "chess960"; examples.append(variant)
        illegal = self.record(moves="1. e4 e5 2. e4"); examples.append(illegal)
        terminal_mismatch = self.record(moves="1. f3 e5 2. g4 Qh4#"); examples.append(terminal_mismatch)
        for record in examples:
            with self.subTest(record=record):
                with self.assertRaises(ValueError):
                    human_data.parse_record(record)

    def test_chronological_whole_date_splits_and_deduplication(self):
        records = [self.record(i) for i in reversed(range(10))]
        duplicate = deepcopy(records[0]); duplicate["game_id"] = "different-url-same-game"
        records.extend([deepcopy(records[1]), duplicate])
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.prepare(directory, records)
            self.assertEqual(manifest["status"], "completed_with_rejections")
            self.assertEqual(manifest["input_records"], 12)
            self.assertEqual(manifest["accepted_games"], 10)
            self.assertEqual(manifest["rejected_counts"], {"duplicate_game_id": 1, "duplicate_game_fingerprint": 1})
            self.assertEqual([manifest["splits"][s]["games"] for s in human_data.SPLITS], [8, 1, 1])
            split_records = {s: list(human_data.iter_game_records(output, s)) for s in human_data.SPLITS}
            self.assertLess(split_records["train"][-1]["end_time"], split_records["validation"][0]["end_time"])
            self.assertLess(split_records["validation"][-1]["end_time"], split_records["test"][0]["end_time"])
            self.assertEqual(set(r["game_id"] for rows in split_records.values() for r in rows), {f"game-{i}" for i in range(10)})

    def test_date_boundaries_keep_sessions_together(self):
        records = [human_data.parse_record(self.record(i)) for i in range(10)]
        for index in (7, 8):
            records[index]["end_time"] = records[6]["end_time"] + index
        human_data.assign_splits(records)
        self.assertEqual(len({r["split"] for r in records if r["end_time"] // 86400 == records[6]["end_time"] // 86400}), 1)
        with self.assertRaisesRegex(ValueError, "three UTC dates"):
            human_data.assign_splits(records[:2])

    def test_minibatches_roundtrip_and_shuffling_are_bounded_deterministic(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.prepare(directory)
            self.assertTrue(all(s["positions"] <= 5 for s in manifest["shards"]))
            batches = list(human_data.iter_batches(output, "train", 3))
            self.assertEqual(sum(len(batch["actions"]) for batch in batches), 32)
            first = batches[0]
            self.assertTrue(torch.equal(first["states"][0], encode_gamestate(GameState())))
            self.assertEqual(first["states"].dtype, torch.float32)
            self.assertEqual(first["actions"].dtype, torch.int64)
            self.assertEqual(first["policy_mask"].dtype, torch.bool)
            self.assertEqual(first["value_mask"].dtype, torch.bool)
            self.assertTrue(all(batch["value_mask"].all() for batch in batches))
            self.assertEqual(first["plies"].tolist(), [0, 1, 2])
            explicit_default = list(human_data.iter_batches(output, "train", 3,
                                                           policy_opening_plies=None, value_tail_plies=None))
            for actual, expected in zip(batches, explicit_default):
                self.assertEqual(actual.keys(), expected.keys())
                for key in actual:
                    self.assertTrue(torch.equal(actual[key], expected[key]))
            def order(seed):
                return [(int(g), int(p)) for batch in human_data.iter_batches(output, "train", 3, seed, True)
                        for g, p in zip(batch["game_indices"], batch["plies"])]
            before = np.random.get_state()
            self.assertEqual(order(10), order(10))
            self.assertNotEqual(order(10), order(11))
            self.assertEqual(sorted(order(10)), sorted(order(11)))
            after = np.random.get_state()
            self.assertTrue(np.array_equal(before[1], after[1]))
            with self.assertRaises(FileExistsError):
                human_data.prepare_dataset(Path(directory) / "source.jsonl", output)

    def long_record(self, index, target_color="w"):
        return self.record(index, target_color, moves=(
            "1. e4 e5 2. Nf3 Nc6 3. Bb5 a6 4. Ba4 Nf6 5. O-O Be7 "
            "6. Re1 b5 7. Bb3 d6 8. c3 O-O 9. h3 Nb8 10. d4 Nbd7 "
            "11. c4 c6 12. Nc3 Qc7 13. Be3 Bb7 14. Rc1 Rfe8 15. cxb5 axb5 16. Nxb5"))

    def test_windows_use_full_odd_game_lengths_across_shards(self):
        for target in ("w", "b"):
            with self.subTest(target=target), tempfile.TemporaryDirectory() as directory:
                records = [self.long_record(i, target) for i in range(3)]
                output, manifest = self.prepare(directory, records, shard_size=7)
                game = next(human_data.iter_game_records(output, "train"))
                self.assertEqual(len(game["moves"]), 31)
                expected_policy = list(range(0 if target == "w" else 1, 10, 2))
                expected_tail = list(range(21, 31))
                expected_plies = expected_policy + expected_tail
                batches = list(human_data.iter_batches(output, "train", 4,
                                                       policy_opening_plies=10, value_tail_plies=10))
                self.assertEqual([int(p) for batch in batches for p in batch["plies"]], expected_plies)
                self.assertTrue(all(0 < len(batch["actions"]) <= 4 for batch in batches))
                self.assertEqual(sum(int(batch["policy_mask"].sum()) for batch in batches), 5)
                self.assertEqual(sum(int(batch["value_mask"].sum()) for batch in batches), 10)
                reference_arrays = human_data.encode_record(game)
                for batch in batches:
                    self.assertTrue((batch["policy_mask"] | batch["value_mask"]).all())
                    self.assertFalse((batch["policy_mask"] & batch["value_mask"]).any())
                    for row, ply in enumerate(batch["plies"].tolist()):
                        self.assertEqual(bool(batch["policy_mask"][row]), ply in expected_policy)
                        self.assertEqual(bool(batch["value_mask"][row]), ply in expected_tail)
                        self.assertEqual(int(batch["game_indices"][row]), game["game_index"])
                        self.assertEqual(int(batch["actions"][row]), int(reference_arrays["actions"][ply]))
                        self.assertEqual(float(batch["values"][row]), float(reference_arrays["values"][ply]))
                        encoded = torch.from_numpy(reference_arrays["states"][ply].astype(np.float32))
                        encoded[18] /= 100; encoded[19] /= 3
                        self.assertTrue(torch.equal(batch["states"][row], encoded))
                # Count-only inspection reads game metadata, not NPZ state tensors.
                with patch.object(human_data.np, "load", side_effect=AssertionError("counts must not decode shards")):
                    counts = human_data.supervision_counts(output, 10, 10)
                self.assertEqual(counts["policy_opening_plies"], 10)
                self.assertEqual(counts["value_tail_plies"], 10)
                self.assertEqual(counts["splits"]["train"], {"games": 1, "positions": 31,
                                 "policy_positions": 5, "value_positions": 10, "union_positions": 15})
                self.assertEqual(manifest["splits"]["train"]["positions"], 31)

    def test_short_game_overlap_and_black_initial_turn(self):
        board = reference.Board(); board.push_uci("e2e4")
        fen = board.fen(en_passant="fen")
        records = [self.record(i, "b", moves="1... e5 2. Nf3 Nc6 3. Bb5 a6") for i in range(3)]
        for record in records:
            record["pgn"] = record["pgn"].replace('[Result "1-0"]', '[Result "1-0"]\n[SetUp "1"]\n[FEN "' + fen + '"]')
        with tempfile.TemporaryDirectory() as directory:
            output, _ = self.prepare(directory, records, shard_size=2)
            for opening, tail, expected, policy, value in (
                    (10, 10, [0, 1, 2, 3, 4], [0, 2, 4], [0, 1, 2, 3, 4]),
                    (3, 3, [0, 2, 3, 4], [0, 2], [2, 3, 4]),
                    (1, 1, [0, 4], [0], [4])):
                with self.subTest(opening=opening, tail=tail):
                    batches = list(human_data.iter_batches(output, "train", 8,
                        policy_opening_plies=opening, value_tail_plies=tail))
                    self.assertEqual([int(p) for b in batches for p in b["plies"]], expected)
                    self.assertEqual([int(p) for b in batches for p in b["plies"][b["policy_mask"]]], policy)
                    self.assertEqual([int(p) for b in batches for p in b["plies"][b["value_mask"]]], value)
                    counts = human_data.supervision_counts(output, opening, tail)["splits"]["train"]
                    self.assertEqual(counts["policy_positions"], len(policy))
                    self.assertEqual(counts["value_positions"], len(value))
                    self.assertEqual(counts["union_positions"], len(expected))
                    for batch in batches:
                        for p, z in zip(batch["plies"].tolist(), batch["values"].tolist()):
                            self.assertEqual(z, -1 if p % 2 == 0 else 1)

    def test_single_window_preserves_unspecified_objective_and_shuffle(self):
        records = [self.long_record(i, "b" if i % 2 else "w") for i in range(10)]
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.prepare(directory, records, shard_size=9)
            for opening, tail in ((None, None), (10, None), (None, 10), (10, 10)):
                counts = human_data.supervision_counts(output, opening, tail)
                for split in human_data.SPLITS:
                    kwargs = dict(policy_opening_plies=opening, value_tail_plies=tail)
                    actual = list(human_data.iter_batches(output, split, 5, **kwargs))
                    totals = counts["splits"][split]
                    self.assertEqual(sum(len(b["actions"]) for b in actual), totals["union_positions"])
                    self.assertEqual(sum(int(b["policy_mask"].sum()) for b in actual), totals["policy_positions"])
                    self.assertEqual(sum(int(b["value_mask"].sum()) for b in actual), totals["value_positions"])
                    if tail is None:
                        self.assertEqual(totals["union_positions"], manifest["splits"][split]["positions"])
                    if opening is None:
                        self.assertEqual(totals["policy_positions"], manifest["splits"][split]["policy_positions"])
                def signatures(seed):
                    return [(int(g), int(p), bool(pm), bool(vm))
                            for batch in human_data.iter_batches(output, "train", 5, seed, True, **kwargs)
                            for g, p, pm, vm in zip(batch["game_indices"], batch["plies"], batch["policy_mask"], batch["value_mask"])]
                self.assertEqual(signatures(13), signatures(13))
                self.assertNotEqual(signatures(13), signatures(14))
                self.assertEqual(sorted(signatures(13)), sorted(signatures(14)))

    def test_windows_reject_invalid_sizes_and_modified_game_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            output, _ = self.prepare(directory)
            for name in ("policy_opening_plies", "value_tail_plies"):
                for bad in (0, -1, True, False, 1.5, "10"):
                    with self.subTest(name=name, value=bad):
                        with self.assertRaisesRegex(ValueError, "positive integer"):
                            list(human_data.iter_batches(output, "train", 8, **{name: bad}))
                        with self.assertRaisesRegex(ValueError, "positive integer"):
                            human_data.supervision_counts(output, **{name: bad})
            with (output / "games.jsonl").open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                list(human_data.iter_batches(output, "train", 8, policy_opening_plies=10, value_tail_plies=10))
            with self.assertRaisesRegex(ValueError, "SHA256"):
                human_data.supervision_counts(output, 10, 10)

    def test_failed_preparation_cannot_be_loaded(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                self.prepare(directory, [self.record()])
            output = Path(directory) / "prepared"
            self.assertEqual(json.loads((output / "manifest.json").read_text())["status"], "failed")
            with self.assertRaisesRegex(ValueError, "incomplete or failed"):
                human_data.load_manifest(output)

    def test_modified_games_and_shards_fail_integrity_checks(self):
        with tempfile.TemporaryDirectory() as directory:
            output, manifest = self.prepare(directory)
            path = output / manifest["shards"][0]["path"]
            with path.open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                list(human_data.iter_batches(output, "train", 8))
            path = output / "games.jsonl"
            with path.open("a") as stream:
                stream.write("\n")
            with self.assertRaisesRegex(ValueError, "SHA256"):
                list(human_data.iter_game_records(output, "test"))


if __name__ == "__main__":
    unittest.main()
