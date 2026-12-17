"""Verify the worked examples required by the companion repo brief."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]


class BookVerificationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.labs = {
            part: runpy.run_path(str(ROOT / f"part-{part:02}" / "labs.py"))
            for part in (1, 2, 3)
        }

    def run_chapter(self, part, chapter, **kwargs):
        output = io.StringIO()
        with redirect_stdout(output):
            result = self.labs[part][f"run_{chapter}"](**kwargs)
        return result, output.getvalue()

    def test_c01_bytes_bpe_and_loss(self):
        result, _ = self.run_chapter(1, "c01")
        self.assertEqual(result["pn_2841_hex_bytes"], "50 4e 2d 32 38 34 31")
        self.assertEqual(result["pn_2841_ids"], [257, 50, 56, 52, 49])
        self.assertEqual(result["xpn_3_ids"], [88, 257, 51])
        self.assertEqual(result["unicode_ma_bytes"], {"nfc": "4d c3 a3", "nfd": "4d 61 cc 83"})
        self.assertEqual(result["next_token"], {
            "open_a": [0.75, 0.25],
            "open_a_carrier": [0.8, 0.2],
            "open_a_ticket": [0.25, 0.75],
            "neg_log_loss_trace_carrier": 0.223144,
            "neg_log_loss_trace_ticket": 1.386294,
        })
        self.assertEqual(result["o200k_base"], {
            "delivered_vs_space_delivered": [2, 1],
            "Ma_vs_Ma_accent": [5, 6],
            "json_default_vs_compact": [10, 9],
        })

    def test_c02_attention_and_trace_logits(self):
        result, output = self.run_chapter(1, "c02")
        self.assertEqual(result["scaled_scores"], [1.414214, 0.0, -1.414214])
        self.assertEqual(result["attention_weights"], [0.767918, 0.186694, 0.045388])
        self.assertEqual(result["value_mix"], [-0.626613, -0.909223])
        self.assertEqual(result["R1"], [0.373387, -1.909223, -1.0, 1.0])
        self.assertEqual(result["LN2"], [0.664566, -1.338408, -0.540571, 1.214413])
        self.assertEqual(result["R2"], [0.373387, -1.412948, -1.0, 0.840832])
        self.assertEqual(result["LN3"], [0.721233, -1.192929, -0.750431, 1.222127])
        self.assertEqual(result["last_row_logits"], {
            "tracking": 0.692035,
            "scan": -1.664626,
            "delivered": 2.664594,
            "buyer": -0.662837,
            "trace": 1.972559,
            "claim": -1.471664,
        })
        self.assertEqual(result["top_token"], "delivered")
        self.assertEqual(result["alt_trace"]["value_mix"], [-0.894285, -0.78857])
        self.assertEqual(result["alt_trace"]["top_token"], "delivered")
        self.assertEqual(result["LN3_full_trace_logit"], 1.972559)
        self.assertEqual(result["mlp_ablate_update"], [0.0, 0.841192, 0.0, -0.158808])
        self.assertEqual(result["LN3_ablate_trace_logit"], 2.276544)
        self.assertIn("Full-block trace logit  : 1.972559", output)
        self.assertIn("-> trace logit=2.276544", output)

    def test_c02_interventions_and_cosines(self):
        result, _ = self.run_chapter(1, "c02")
        self.assertEqual(result["interventions"], {
            "base": {"weights": [0.25, 0.75], "mix": 5.0},
            "swap_values": {"weights": [0.25, 0.75], "mix": 3.0},
            "flip_query": {"weights": [0.75, 0.25], "mix": 3.0},
            "masked_future_raw_dot": 1552.118726,
        })
        self.assertEqual(result["cosine_retrieval"], {
            "ParcelNorth_r6": 1.000000,
            "RiverParcel_r7": 0.980581,
            "ParcelNorth_r7": 0.948683,
            "transfer_r7": 0.961524,
            "transfer_r8": 0.882353,
        })

    def test_c03_usage_and_retry_costs(self):
        result, output = self.run_chapter(1, "c03", write_report=False)
        self.assertEqual(result["provider_pricing_usd"], {
            "openai_responses": 0.02315,
            "anthropic_messages": 0.02265,
            "malformed_controls_rejected": 2,
        })
        self.assertIn("malformed rejected: 2/2", output)
        self.assertEqual(result["lanes"], {
            "baseline": {
                "ordinary_input_usd": 0.03000, "cache_read_usd": 0.00300, "generated_output_usd": 0.02400,
                "total_usd": 0.05700, "attempts": 3, "unique_accepted": 3,
                "cost_per_attempt": 0.01900, "cost_per_accepted_ticket": 0.01900,
            },
            "rewrite": {
                "ordinary_input_usd": 0.02320, "cache_read_usd": 0.00300, "generated_output_usd": 0.02720,
                "total_usd": 0.05340, "attempts": 5, "unique_accepted": 2,
                "cost_per_attempt": 0.01068, "cost_per_accepted_ticket": 0.02670,
            },
        })

    def test_c04_midpoint_counts_and_transfer(self):
        result, _ = self.run_chapter(2, "c04")
        self.assertEqual([(row["fixture"], row["counts"], row["action_passes"]) for row in result["worked"]], [
            ("A-cool", [74, 26, 0, 0], 100),
            ("A-base", [53, 31, 16, 0], 84),
            ("A-warm", [43, 33, 24, 0], 76),
            ("B-sharp", [100, 0, 0, 0], 100),
        ])
        self.assertEqual(result["worked"][1]["final_probs"], [0.526316, 0.315789, 0.157895, 0.0])
        self.assertEqual([(row["fixture"], row["action_passes"]) for row in result["transfer"]], [
            ("T-base", 89), ("T-tight-p", 100), ("T-cool", 100),
        ])

    def test_c05_packet_sizes_and_decisions(self):
        result, _ = self.run_chapter(2, "c05")
        packets = result["packets"]
        # Second Edition compact UTF-8 payloads include the complete PN-P17 snapshot.
        self.assertEqual([row["request_bytes"] for row in packets], [1265, 1788, 1789])
        self.assertEqual([(row["authored_action"], row["format_pass"], row["decision_pass"]) for row in packets], [
            ("trace", False, True), ("trace", True, True), ("reship", True, False),
        ])
        self.assertEqual(result["example_overhead_bytes"], 523)
        self.assertEqual(result["transfer_pn_2912_expected"], "trace")

    def test_c06_claim_verdicts_and_key_decisions(self):
        result, _ = self.run_chapter(2, "c06")
        self.assertEqual({
            row["replay"]: (row["key_decision"], [claim["verdict"] for claim in row["claims"]])
            for row in result["replays"]
        }, {
            "R6-clean": ("trace", ["Supported", "Supported"]),
            "R6-porch": ("trace", ["Supported", "Unestablished", "Contradicted"]),
            "R6-gap": ("ask_evidence", ["Supported", "Supported"]),
            "R6-transfer": ("human_review", ["Supported", "Supported", "Unestablished"]),
        })

    def test_c07_route_acceptance_costs_and_transfer(self):
        result, _ = self.run_chapter(2, "c07")
        self.assertEqual(result["routes"], {
            "answer_only": {"accepted": 1, "attempted": 2, "total_est_usd": 0.001120, "usd_per_accepted": 0.001120},
            "public_checksheet": {"accepted": 2, "attempted": 2, "total_est_usd": 0.001728, "usd_per_accepted": 0.000864},
        })
        worked = result["attempts"]["public_checksheet"][1]
        self.assertEqual(worked["case"], "PN-3042")
        self.assertEqual(worked["estimated_usd"], 0.001040)
        self.assertEqual((worked["input_tokens"], worked["output_tokens"], worked["reasoning_tokens"]), (200, 80, 48))
        self.assertEqual(result["transfer_expected"], {"PN-3043": "reship", "PN-3044": "monitor_trace"})

    def test_c08_sgd_and_lora(self):
        result, _ = self.run_chapter(3, "c08")
        trace, reship = result["sgd_trace"]
        self.assertEqual((trace["w_before"], trace["w_after"], reship["w_before"], reship["w_after"]),
                         (0.0, 0.5, 0.5, -0.122459))
        self.assertEqual(trace["p_trace_after"], 0.622459)
        self.assertEqual(trace["loss_after"], 0.474077)
        self.assertEqual(reship["p_trace_before"], 0.622459)
        self.assertEqual(reship["p_trace_after"], 0.469423)
        self.assertEqual((reship["loss_before"], reship["loss_after"]), (0.974077, 0.633791))
        self.assertEqual(result["lora_worked"]["combined"], [6, -1])
        self.assertEqual(result["lora_transfer"]["Ax"], [0])
        self.assertEqual(result["lora_transfer"]["combined"], [4, 0])

    def test_c09_vision_replay_verdicts(self):
        result, _ = self.run_chapter(3, "c09")
        replays = {row["replay"]: row for row in result["replays"]}
        self.assertEqual({key: (row["accepted"], row["judgment"]) for key, row in replays.items()}, {
            "V-clear": (True, "All exact"),
            "V-abstain": (True, "Correct abstention"),
            "V-lucky": (False, "Unsupported guess"),
            "V-transpose": (False, "Wrong value"),
            "V-transfer": (True, "Correct abstention"),
        })
        self.assertEqual(replays["V-lucky"]["fields"]["depot"], "Unsupported guess")
        self.assertEqual(replays["V-transpose"]["fields"]["route"], "Wrong value")
        self.assertEqual(replays["V-transfer"]["fields"]["service"], "Correct abstention")
        self.assertEqual(result["visual_token_example"], {
            "width": 672, "height": 448, "cell_size": 28, "estimated_tokens": 384,
        })

    def test_c09_abstention_cannot_hide_a_wrong_visible_value(self):
        fixtures = ROOT / "part-03" / "fixtures"
        keys = json.loads((fixtures / "label-keys.json").read_text(encoding="utf-8"))
        variant = keys["variants"]["PN-3161-transfer"]
        result = self.labs[3]["grade_vision_replay"]({"case_ref": "PN-3160", "service": "unreadable"}, variant)
        self.assertFalse(result["accepted"])
        self.assertEqual(result["judgment"], "Wrong value")

    def test_c09_label_png_fixtures(self):
        fixtures = ROOT / "part-03" / "fixtures"
        keys = json.loads((fixtures / "label-keys.json").read_text(encoding="utf-8"))
        assets = {variant["asset"] for variant in keys["variants"].values()}
        self.assertEqual(assets, {"labels/PN-3160-clear.png", "labels/PN-3160-covered.png", "labels/PN-3161-transfer.png"})
        for asset in assets:
            with self.subTest(asset=asset), (fixtures / asset).open("rb") as png:
                self.assertEqual(png.read(8), b"\x89PNG\r\n\x1a\n")

    def test_c10_capstone_routes_and_costs(self):
        result, output = self.run_chapter(3, "c10")
        self.assertEqual({
            key: (row["common_text_accepted"], row["native_image_accepted"],
                  row["image_total_est_usd"], row["image_est_usd_per_accepted"])
            for key, row in result["routes"].items()
        }, {
            "Hosted": ("3 / 3", "2 / 2", 0.002700, 0.001350),
            "Gemma": ("1 / 3", "1 / 2", 0.002000, 0.002000),
            "Mistral": ("2 / 3", "Ineligible", None, None),
            "Gateway": ("2 / 3", "Image unverified", None, None),
        })
        self.assertIn("$0.001350", output)
        # Verify per-attempt logs, independent grading controls, and skipped cases (PAGE 78-79)
        self.assertEqual(len(result["attempts"]), 16)
        self.assertEqual(len(result["skipped_cases"]), 4)
        by_key = {(a["route"], a["case_id"]): a for a in result["attempts"]}
        # Control 1: Gemma PN-2870 broken JSON -> no action/evidence grade assigned
        g2870 = by_key[("Gemma", "PN-2870")]["grade"]
        self.assertFalse(g2870["format_pass"])
        self.assertIsNone(g2870["action_pass"])
        self.assertIsNone(g2870["evidence_pass"])
        # Control 2: Gemma PN-3042 valid form + supported fields, wrong action
        g3042 = by_key[("Gemma", "PN-3042")]["grade"]
        self.assertTrue(g3042["format_pass"])
        self.assertTrue(g3042["evidence_pass"])
        self.assertFalse(g3042["action_pass"])
        # Control 3: Mistral PN-3042 correct action + unsupported porch claim
        m3042 = by_key[("Mistral", "PN-3042")]["grade"]
        self.assertTrue(m3042["action_pass"])
        self.assertFalse(m3042["evidence_pass"])
        # Control 4: Gateway PN-3042 correct action, numeric 1 instead of boolean true
        gw3042 = by_key[("Gateway", "PN-3042")]["grade"]
        self.assertTrue(gw3042["action_pass"])
        self.assertFalse(gw3042["evidence_type_check"])
        self.assertFalse(gw3042["evidence_pass"])
        # Control 5: Gemma PN-3160-covered invented hidden depot string
        gcov = by_key[("Gemma", "PN-3160-covered")]["grade"]
        self.assertFalse(gcov["accepted"])
        self.assertIn("hidden field", gcov["grader_note"])
        # Image assets have real SHA-256 prefixes (not 'missing')
        self.assertNotEqual(by_key[("Hosted", "PN-3160-clear")]["request_log"]["image_digest_sha256_prefix"], "missing")

    def test_c10_transfer_case(self):
        result, _ = self.run_chapter(3, "c10", case_filter="PN-3198")
        self.assertEqual(result["case"], "PN-3198")
        self.assertEqual(result["policy_id"], "PN-P17")
        self.assertEqual(result["document_eligible_routes"], ["Hosted", "Gemma"])
        self.assertEqual(result["recommended_first_pilot"], "Hosted")
        self.assertEqual(result["matched_rule"], "P17.2")
        self.assertEqual(result["expected_action"], "human_review")
        self.assertEqual(result["authored_reply"]["action"], "reship")
        self.assertTrue(result["format_pass"])
        self.assertTrue(result["evidence_pass"])
        self.assertFalse(result["decision_pass"])
        self.assertFalse(result["accepted"])

    def test_c10_replay_is_byte_identical(self):
        with tempfile.TemporaryDirectory() as directory:
            paths = [Path(directory) / name for name in ("capstone-a.json", "capstone-b.json")]
            for path in paths:
                subprocess.run(
                    [sys.executable, "-X", "utf8", "-B", "labs.py", "c10", "--replay", str(path)],
                    cwd=ROOT / "part-03", check=True, capture_output=True, encoding="utf-8",
                )
            first, second = (path.read_bytes() for path in paths)
        self.assertEqual(first, second)
        # Exact serialization also rejects timestamp or path metadata added to the replay.
        result, _ = self.run_chapter(3, "c10")
        data = {"part": "part-03", "results": {"c10": result}}
        self.assertEqual(first, (json.dumps(data, indent=2, sort_keys=True) + "\n").encode("utf-8"))


if __name__ == "__main__":
    unittest.main()
