"""One-variable controls for the Second Edition. Run with pytest or unittest."""

import io
import json
import runpy
import unittest
from contextlib import redirect_stdout
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

import tiktoken

ROOT = Path(__file__).resolve().parents[1]
P1, P2, P3 = [runpy.run_path(str(ROOT / f"part-0{i}/labs.py")) for i in (1, 2, 3)]


def fixture(part, name):
    return json.loads((part["FIXTURES"] / f"{name}.json").read_text(encoding="utf8"))


def run(func, **kwargs):
    with redirect_stdout(io.StringIO()):
        return func(**kwargs)


class TokenTests(unittest.TestCase):
    def test_both_encodings_round_trip(self):
        logs = run(P1["run_c01"])["token_logs"]
        for name, counts in [("o200k_base", [2, 2]), ("cl100k_base", [2, 3])]:
            rows = logs[name]
            self.assertEqual([x["count"] for x in rows[6:8]], counts)
            for row in rows:
                self.assertEqual(row["ids"], tiktoken.get_encoding(name).encode(row["text"]))
                self.assertEqual(bytes.fromhex(" ".join(row["bytes"])), row["text"].encode())
        self.assertEqual(logs["o200k_base"][1]["ids"], [14942])
        self.assertEqual(logs["o200k_base"][-1]["bytes"], ["f0 9f 93", "a6"])

    def test_live_encoder_used(self):
        real = tiktoken.get_encoding
        with patch.object(tiktoken, "get_encoding", side_effect=lambda name: real("cl100k_base")):
            rows = run(P1["run_c01"])["token_logs"]["o200k_base"]
        self.assertEqual(rows[7]["count"], 3)


class PacketTests(unittest.TestCase):
    def setUp(self):
        self.data = fixture(P1, "usage")
        self.good = self.data["examples"][2]
        self.shapes = self.data["provider_usage_shapes"]
        self.rates = self.data["rate_card_usd_per_1m"]

    def report(self):
        return run(P1["run_c03"], data=self.data, write_report=False)

    def test_seven_independent_counts(self):
        rows = self.report()["packets"]
        self.assertEqual([a["input_tokens"] for a in rows], [70, 44, 51, 53, 47, 51, 51])
        for a in rows:
            raw = "\n\n".join(a["packet"][k] for k in ("instruction", "rule", "history", "question"))
            self.assertEqual(a["raw_request"], raw)
            self.assertEqual(a["plan_tokens"], len(tiktoken.get_encoding("o200k_base").encode(raw)) + 44)
        self.assertEqual([a["reply_pass"] for a in rows], [None, None, True, True, None, None, False])

    def test_position_pair(self):
        rows = self.report()["position_pair"]
        self.assertEqual([r["input_tokens"] for r in rows], [56, 56])
        self.assertEqual(rows[1]["evidence_offset"] - rows[0]["evidence_offset"], 29)
        self.assertTrue(all(r["reply_pass"] for r in rows))

    def test_question_changes_budget(self):
        self.good["packet"]["question"] += " Elaborate." * 9
        self.assertFalse(self.report()["packets"][2]["capacity_pass"])

    def test_missing_photo_blocks_reply(self):
        self.good["packet"]["history"] = self.good["packet"]["history"].replace(" Photo: none.", "")
        r = self.report()["packets"][2]
        self.assertFalse(r["packet_pass"])
        self.assertFalse(r["checks"]["photo"])
        self.assertIsNone(r["reply_pass"])
        self.assertEqual(r["input_tokens"], 47)

    def test_stale_rule(self):
        self.good["packet"]["rule"] = self.good["packet"]["rule"].replace("/r7", "/r6")
        self.assertFalse(self.report()["packets"][2]["checks"]["rule"])

    def test_bad_reply_only(self):
        before = self.report()["packets"][2]
        self.good["reply"] = self.good["reply"].replace("none", "present")
        after = self.report()["packets"][2]
        self.assertEqual(before["raw_request"], after["raw_request"])
        self.assertTrue(after["packet_pass"])
        self.assertFalse(after["reply_pass"])

    def test_format_id_action(self):
        for k, val, reason in [
            ("extra", True, "Format"),
            ("case", "PN-9999", "Wrong ID"),
            ("action", "reship", "Wrong action"),
        ]:
            with self.subTest(k=k):
                example = deepcopy(self.good)
                example["reply"] = json.dumps({**json.loads(example["reply"]), k: val})
                self.assertEqual(P1["diagnose"](example, self.data)["finding"], reason)

    def test_retry_cost_depends_on_real_grade(self):
        self.data["attempt_ledger"]["rewrite"][-1]["reply"] = self.data["attempt_ledger"]["rewrite"][-1][
            "reply"
        ].replace("2842", "2843")
        self.assertEqual(self.report()["lanes"]["rewrite"]["unique_accepted"], 3)

    def test_zero_accepted(self):
        for row in self.data["attempt_ledger"]["baseline"]:
            row["reply"] = "{"
        self.assertIsNone(self.report()["lanes"]["baseline"]["cost_per_accepted_ticket"])

    def test_responses_aggregate(self):
        self.shapes["openai_responses"]["input_tokens_details"]["cache_write_tokens"] = 7777
        with self.assertRaises(ValueError):
            self.report()

    def test_messages_aggregate(self):
        self.shapes["anthropic_messages"]["cache_creation_input_tokens"] = 7777
        with self.assertRaises(ValueError):
            self.report()

    def test_totals_both_shapes(self):
        for name, fn in [("openai_responses", "price_responses"), ("anthropic_messages", "price_messages")]:
            with self.subTest(shape=name), self.assertRaises(ValueError):
                P1[fn]({**self.shapes[name], "total_tokens": 11111}, self.rates)

    def test_negative_and_excess_cached(self):
        for value in (-1, 10000):
            self.shapes["openai_responses"]["input_tokens_details"]["cached_tokens"] = value
            with self.assertRaises(ValueError):
                self.report()


class PolicyTests(unittest.TestCase):
    def setUp(self):
        self.tickets = fixture(P2, "tickets")

    def test_required_fields_individually(self):
        for k in ("buyer_claim", "tracking_status", "photo_status"):
            for value in (None, "", "missing"):
                ticket = self.tickets["PN-2841"].copy()
                if value == "missing":
                    ticket.pop(k)
                else:
                    ticket[k] = value
                with self.subTest(k=k, value=value):
                    self.assertEqual(P2["evaluate_pn_p17"](ticket), "ask_evidence")

    def test_prior_precedes_permission(self):
        t = self.tickets["PN-3042"]
        self.assertTrue(t["reship_authorized"])
        self.assertEqual(P2["evaluate_pn_p17"](t), "human_review")
        self.assertEqual(P2["evaluate_pn_p17"]({**t, "prior_replacement": False}), "reship")

    def test_monitor_trace_action(self):
        self.assertIn("monitor_trace", P2["load_policy"]()["allowed_actions"])
        self.assertEqual(P2["evaluate_pn_p17"](self.tickets["PN-3044"]), "monitor_trace")

    def test_utf8_payload(self):
        cfg = fixture(P2, "prompts")
        before = run(P2["run_c05"], cfg=cfg)["packets"]
        cfg["examples"]["E17-A"]["ticket"]["buyer_claim"] += "ã"
        after = run(P2["run_c05"], cfg=cfg)["packets"]
        self.assertEqual([b["request_bytes"] - a["request_bytes"] for a, b in zip(before, after)], [0, 2, 0])
        for g in after:
            self.assertEqual(g["request_bytes"], len(g["request_log"].encode()))
            self.assertEqual(json.loads(g["request_log"])["messages"][-1]["role"], "user")

    def test_prompt_variants(self):
        cases = run(P2["run_c05"])["other_cases"]
        for case in ("PN-2864", "PN-2870"):
            self.assertEqual(sum(g["accepted"] for g in cases[case]), 3)
        by_defect = {g["first_defect"]: g for g in cases["PN-2912"]}
        for defect in ("missing policy", "stale example"):
            row = by_defect[defect]
            self.assertTrue(row["format_pass"])
            self.assertFalse(row["decision_pass"])
            self.assertEqual("PN-P17" in row["request_log"], defect != "missing policy")
        self.assertTrue(by_defect[None]["accepted"])

    def test_location_flip(self):
        cfg = fixture(P2, "claims")
        records = cfg["records"]
        records["PN-2841"]["CAR-2841@2.location"] = "locker"
        r = run(P2["run_c06"], records=records)["replays"][1]
        self.assertEqual(r["claims"][1]["verdict"], "Contradicted")
        self.assertFalse(r["sendable"])

    def test_missing_photo_changes_both_decision_and_verdict(self):
        records = fixture(P2, "claims")["records"]
        records["PN-2841"]["IMG-2841@2.status"] = None
        r = run(P2["run_c06"], records=records)["replays"][1]
        self.assertFalse(r["decision_pass"])
        self.assertEqual(r["claims"][2]["verdict"], "Unestablished")

    def test_span_omission_reordering_and_text(self):
        for kind in ("omit", "swap", "edit", "gap"):
            rows = fixture(P2, "claims")["replays"]
            spans = rows[1]["spans"]
            if kind == "omit":
                spans.pop()
            if kind == "swap":
                spans.reverse()
            if kind == "edit":
                rows[1]["reply"]["message"] += "!"
            if kind == "gap":
                spans[1]["start"] += 1
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                run(P2["run_c06"], replays=rows)

    def test_decision_and_format_are_independent(self):
        rows = fixture(P2, "claims")["replays"]
        rows[0]["reply"]["action"] = "reship"
        r = run(P2["run_c06"], replays=rows)["replays"][0]
        self.assertTrue(r["format_pass"] and r["grounded"])
        self.assertFalse(r["decision_pass"] or r["sendable"])

    def test_sheet_wrong_order(self):
        cfg = fixture(P2, "checksheets")
        row = cfg["routes"]["public_checksheet"][1]
        row["rule_order"][2:] = reversed(row["rule_order"][2:])
        r = run(P2["run_c07"], cfg=cfg)
        self.assertTrue(r["attempts"]["public_checksheet"][1]["action_pass"])
        self.assertEqual(r["routes"]["public_checksheet"]["accepted"], 1)
        self.assertEqual(r["routes"]["public_checksheet"]["usd_per_accepted"], 0.001728)

    def test_sheet_wrong_fact_or_type(self):
        for val in (False, 1):
            cfg = fixture(P2, "checksheets")
            cfg["routes"]["public_checksheet"][1]["facts"]["prior_replacement"] = val
            g = run(P2["run_c07"], cfg=cfg)["attempts"]["public_checksheet"][1]
            self.assertTrue(g["action_pass"] and g["order_pass"])
            self.assertFalse(g["facts_pass"] or g["accepted"])

    def test_transfer_and_negative_controls(self):
        controls = run(P2["run_c07"])["controls"]
        self.assertEqual([r["accepted"] for r in controls], [True, True, False, False])


class ImageTests(unittest.TestCase):
    def setUp(self):
        self.cfg = fixture(P3, "candidates")

    def report(self):
        return run(P3["run_c10"], cfg=self.cfg)

    def test_resize_rounds_each_axis(self):
        g = run(P3["run_c09"], width=673)
        self.assertEqual(g["original_png_px"]["PN-3160-clear"], [2016, 1344])
        self.assertEqual(g["hypothetical_sent_resize_px"], [673, 448])
        self.assertEqual(g["pricing_grid_cells"], [25, 16])
        self.assertEqual(g["visual_token_example"]["estimated_tokens"], 400)
        self.assertEqual(g["llava_separate_example"]["positions"], 576)

    def test_policy_snapshot_and_shared_ticket(self):
        rows = self.report()["attempts"]
        policy = P2["load_policy"]()
        previous = deepcopy(policy)
        policy["rules"][0]["check"] = "modified after replay"
        for row in rows:
            log = row["request_log"]
            self.assertEqual(log["policy"], previous)
            self.assertNotEqual(log["policy"], policy)
            if row["case_id"] == "PN-3042":
                self.assertEqual(log["ticket_fields"], fixture(P2, "tickets")["PN-3042"])

    def test_ground_and_legacy(self):
        for key in self.cfg["cases"]["image"].values():
            self.assertEqual(key["expected_fields"]["service_code"], "GROUND")
        old = run(P3["run_c10"], legacy_images=True)
        for name in ("Hosted", "Gemma"):
            row = old["routes"][name]
            self.assertEqual(row["native_image_accepted"], "0 / 2")
            self.assertIsNone(row["image_est_usd_per_accepted"])

    def test_one_wrong_image_field(self):
        for variant, field, value in [
            ("clear", "service_code", "STD-2D"),
            ("covered", "service_code", "STD-2D"),
            ("clear", "service_code", "GROUNX"),
            ("covered", "depot", "HUB-07"),
        ]:
            cfg = deepcopy(self.cfg)
            row = cfg["routes"]["Hosted"]["image_results"]["PN-3160-" + variant]
            row["raw_response"] = json.dumps({**json.loads(row["raw_response"]), field: value})
            g = run(P3["run_c10"], cfg=cfg)["routes"]["Hosted"]
            self.assertEqual(g["native_image_accepted"], "1 / 2")
            self.assertEqual(g["image_est_usd_per_accepted"], 0.0027)

    def test_bad_image_shape(self):
        self.cfg["routes"]["Hosted"]["image_results"]["PN-3160-clear"]["raw_response"] = "[]"
        self.assertEqual(self.report()["routes"]["Hosted"]["native_image_accepted"], "1 / 2")

    def test_rate_per_route(self):
        self.cfg["rate_card_usd_per_1m"]["input"] = 3
        routes = self.report()["routes"]
        self.assertEqual(routes["Gemma"]["image_total_est_usd"], 0.0028)
        self.assertEqual(routes["Hosted"]["image_total_est_usd"], 0.00381)

    def test_single_usage_change(self):
        self.cfg["routes"]["Gemma"]["image_results"]["PN-3160-clear"]["usage"]["visual_input_tokens"] += 1
        self.assertEqual(self.report()["routes"]["Gemma"]["image_total_est_usd"], 0.002002)

    def test_sha_guard(self):
        self.cfg["cases"]["image"]["PN-3160-clear"]["sha256"] = "wrong"
        with self.assertRaises(ValueError):
            self.report()

    def test_extra_top_level_key_reports_format_error(self):
        row = self.cfg["routes"]["Hosted"]["text_results"]["PN-2841"]
        payload = json.loads(row["raw_response"])
        payload["extra"] = 1
        row["raw_response"] = json.dumps(payload)
        rep = self.report()
        att = next(a for a in rep["attempts"] if a["route"] == "Hosted" and a["case_id"] == "PN-2841")
        g = att["grade"]
        self.assertFalse(g["format_pass"])
        self.assertTrue(g["action_pass"])
        self.assertTrue(g["evidence_pass"])
        self.assertFalse(g["accepted"])
        self.assertIn("unexpected top-level key", g["grader_note"])
        self.assertNotIn("wrong action", g["grader_note"])

    def test_c03_conflicting_photo_fact_blocked(self):
        data = fixture(P1, "usage")
        ex = deepcopy(data["examples"][2])
        ex["packet"]["history"] += " Photo: present."
        res = P1["diagnose"](ex, data)
        self.assertFalse(res["checks"]["photo"])
        self.assertFalse(res["packet_pass"])
        self.assertIsNone(res["reply_pass"])
        self.assertIn("Conflicting", res["finding"])
