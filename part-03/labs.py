"""Part III Local Verification Labs — Large Language Models for Vibe Coders (Nathan Tran).
100% Python 3.12+ standard library (zero external packages required).
Reads Part II's canonical PN-P17 policy from ../part-02/fixtures/policy-pn-p17.json.
Covers:
  c08 : 1-weight SGD update (w: 0 -> 0.5 -> -0.122459), rank-1 LoRA ([6,-1], [4,0]), fixed two-span demo
  c09 : Variant-specific shipping-label vision replay grader (V-clear, V-abstain, V-lucky, V-transpose, V-transfer)
  c10 : 4-route capstone replay (Hosted, Gemma, Mistral, Gateway), --case PN-3198 transfer, byte-identical JSON
  all : Run c08..c10 and optionally write deterministic timestamp-free JSON with --replay <path>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"
ASSETS = FIXTURES / "labels"
PART2_POLICY = HERE.parent / "part-02" / "fixtures" / "policy-pn-p17.json"


def load_part2_policy() -> dict:
    if not PART2_POLICY.exists():
        raise FileNotFoundError(
            f"Missing adjacent Part II policy at {PART2_POLICY}. Keep part-02/ and part-03/ together."
        )
    return json.loads(PART2_POLICY.read_text(encoding="utf-8"))


# ==============================================================================
# C08 — WEIGHT UPDATES (SGD), LORA & FIXED TWO-SPAN EXAMPLE
# ==============================================================================
def sigmoid(w: float) -> float:
    return 1.0 / (1.0 + math.exp(-w))


def matvec(M: list[list[float]], x: list[float]) -> list[float]:
    return [sum(a * b for a, b in zip(row, x)) for row in M]


def run_c08() -> dict:
    cfg = json.loads((FIXTURES / "params.json").read_text(encoding="utf-8"))
    w = cfg["sgd_toy"]["initial_w"]
    lr = cfg["sgd_toy"]["learning_rate"]
    sgd_trace = []
    for st in cfg["sgd_toy"]["steps"]:
        p_before = sigmoid(w)
        y = st["y"]
        loss_before = -math.log(p_before if y == 1 else (1.0 - p_before))
        grad = p_before - y
        w_new = w - lr * grad
        p_after = sigmoid(w_new)
        loss_after = -math.log(p_after if y == 1 else (1.0 - p_after))
        sgd_trace.append(
            {
                "target": st["target_name"],
                "y": y,
                "w_before": round(w, 6),
                "p_trace_before": round(p_before, 6),
                "loss_before": round(loss_before, 6),
                "grad": round(grad, 6),
                "w_after": round(w_new, 6),
                "p_trace_after": round(p_after, 6),
                "loss_after": round(loss_after, 6),
            }
        )
        w = w_new

    lora = cfg["lora_toy"]

    def eval_lora(x: list[float]) -> dict:
        wx = matvec(lora["W"], x)
        ax = matvec(lora["A"], x)
        bax = matvec(lora["B"], ax)
        combined = [a + b for a, b in zip(wx, bax)]
        return {"x": x, "Wx": wx, "Ax": ax, "BAx": bax, "combined": combined}

    lora_worked = eval_lora(lora["worked_x"])
    lora_transfer = eval_lora(lora["transfer_x"])

    print("=== C08 · How training changes behavior ===")
    for st in sgd_trace:
        print(
            f"  SGD target={st['target']:<6} w: {st['w_before']} -> {st['w_after']} "
            f"(p_trace: {st['p_trace_before']} -> {st['p_trace_after']}, loss={st['loss_after']})"
        )
    print(f"  LoRA worked x={lora_worked['x']} -> Wx={lora_worked['Wx']}, BAx={lora_worked['BAx']}, sum={lora_worked['combined']}")
    print(f"  LoRA transfer x={lora_transfer['x']} -> sum={lora_transfer['combined']}")
    for case in cfg["triage_cases"]:
        print(f"  {case['case']}: {case['recommended_fix']}")
    return {
        "chapter": "C08",
        "evidence": cfg["evidence_class"],
        "two_span_example": cfg["two_span_example"],
        "sgd_trace": sgd_trace,
        "lora_worked": lora_worked,
        "lora_transfer": lora_transfer,
        "triage_cases": cfg["triage_cases"],
    }


# ==============================================================================
# C09 — VARIANT-SPECIFIC VISION REPLAY GRADER
# ==============================================================================
def grade_vision_replay(reply: dict, variant: dict) -> dict:
    expected = variant["expected"]
    visible = variant["visible"]
    hidden = variant["hidden_reference"]

    field_verdicts = {}
    for field in variant["requested_fields"]:
        got = reply.get(field)
        exp = expected[field]
        if got == exp:
            if not visible[field] and exp == "unreadable":
                field_verdicts[field] = "Correct abstention"
            else:
                field_verdicts[field] = "Exact match"
        else:
            if not visible[field] and got == hidden.get(field):
                field_verdicts[field] = "Unsupported guess"
            else:
                field_verdicts[field] = "Wrong value"

    verdicts = set(field_verdicts.values())
    judgment = next(
        (label for label in ("Unsupported guess", "Wrong value", "Correct abstention") if label in verdicts),
        "All exact",
    )
    return {"accepted": verdicts <= {"Exact match", "Correct abstention"}, "judgment": judgment, "fields": field_verdicts}


def run_c09() -> dict:
    cfg = json.loads((FIXTURES / "label-keys.json").read_text(encoding="utf-8"))
    variants = cfg["variants"]
    graded = []
    for rp in cfg["replays"]:
        v = variants[rp["variant"]]
        g = grade_vision_replay(rp["reply"], v)
        graded.append({"replay": rp["name"], "variant": rp["variant"], **g})

    # The book's accounting example uses a 672 × 448 input and 28-pixel cells.
    width, height, cell_size = 672, 448, 28
    visual_tokens = math.ceil(width / cell_size) * math.ceil(height / cell_size)
    print("=== C09 · Bring an image into the request ===")
    for g in graded:
        print(f"  {g['replay']:<12} variant={g['variant']:<16} accepted={str(g['accepted']):<5} judgment={g['judgment']}")
    print(f"  Book image-size example: {width} x {height}, {cell_size}-pixel cells -> {visual_tokens} visual tokens")
    return {
        "chapter": "C09",
        "evidence": cfg["evidence_class"],
        "replays": graded,
        "visual_token_example": {"width": width, "height": height, "cell_size": cell_size, "estimated_tokens": visual_tokens},
    }


# ==============================================================================
# C10 — 4-ROUTE CAPSTONE REPLAY & TRANSFER CASE
# ==============================================================================
def run_c10(case_filter: str | None = None) -> dict:
    policy = load_part2_policy()
    cfg = json.loads((FIXTURES / "candidates.json").read_text(encoding="utf-8"))
    rates = cfg["rate_card_usd_per_1m"]

    if case_filter is not None:
        if case_filter not in cfg["transfer_cases"]:
            raise ValueError(f"Unknown transfer case: {case_filter}")
        tc = cfg["transfer_cases"][case_filter]
        record = tc["record"]
        reply = tc["authored_reply"]
        # This control takes the attached-photo branch before the trace/replacement checks.
        photo_rule = next(rule for rule in policy["rules"] if rule["id"] == "P17.2")
        expected_action = photo_rule["on_true"] if record["photo_status"] == "present" else None
        if expected_action is None:
            raise ValueError(f"Transfer case {case_filter} must supply an attached photo")
        format_pass = reply.keys() == {"action", "photo_status"} and reply["action"] in policy["allowed_actions"]
        evidence_pass = reply.get("photo_status") == record["photo_status"]
        decision_pass = reply.get("action") == expected_action
        print(f"=== C10 · Transfer Case {case_filter} ===")
        print(f"  Eligible routes : {tc['document_eligible_routes']} | First pilot: {tc['recommended_first_pilot']}")
        print(f"  {photo_rule['id']} -> {expected_action} | Authored action: {reply['action']} | Accepted: {format_pass and evidence_pass and decision_pass}")
        return {
            "chapter": "C10",
            "policy_id": policy["policy_id"],
            "evidence": cfg["evidence_class"],
            "case": case_filter,
            **tc,
            "matched_rule": photo_rule["id"],
            "expected_action": expected_action,
            "format_pass": format_pass,
            "evidence_pass": evidence_pass,
            "decision_pass": decision_pass,
            "accepted": format_pass and evidence_pass and decision_pass,
        }

    def grade_text_attempt(raw_response: str, case_key: dict) -> dict:
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            return {
                "format_pass": False,
                "action_pass": None,
                "evidence_pass": None,
                "evidence_type_check": None,
                "accepted": False,
                "grader_note": f"Broken JSON ({exc.msg}); no action or evidence grade assigned.",
            }
        if not isinstance(parsed, dict) or "action" not in parsed or not isinstance(parsed.get("evidence"), dict):
            return {
                "format_pass": False,
                "action_pass": None,
                "evidence_pass": None,
                "evidence_type_check": None,
                "accepted": False,
                "grader_note": "Missing required action/evidence JSON contract.",
            }
        format_pass = parsed["action"] in policy["allowed_actions"]
        action_pass = parsed["action"] == case_key["expected_action"]
        supplied_ev = parsed["evidence"]
        record = case_key["record"]
        type_ok = True
        ev_errors: list[str] = []
        for req_k in case_key["decisive_fields"]:
            if req_k not in supplied_ev:
                ev_errors.append(f"missing decisive field '{req_k}'")
        for k, v in supplied_ev.items():
            if k not in record:
                ev_errors.append(f"unsupported claim '{k}' absent from supplied record")
                continue
            expected_v = record[k]
            if type(v) is not type(expected_v):
                type_ok = False
                ev_errors.append(f"type mismatch on '{k}': got {type(v).__name__} ({v!r}), expected {type(expected_v).__name__} ({expected_v!r})")
            elif v != expected_v:
                ev_errors.append(f"value mismatch on '{k}': got {v!r}, expected {expected_v!r}")
        evidence_pass = len(ev_errors) == 0 and type_ok
        accepted = format_pass and action_pass and evidence_pass
        return {
            "format_pass": format_pass,
            "action_pass": action_pass,
            "evidence_pass": evidence_pass,
            "evidence_type_check": type_ok,
            "accepted": accepted,
            "grader_note": "ok" if accepted else "; ".join(ev_errors) if ev_errors else f"wrong action '{parsed['action']}' (expected '{case_key['expected_action']}')",
        }

    def grade_image_attempt(raw_response: str, case_key: dict) -> dict:
        try:
            parsed = json.loads(raw_response)
        except json.JSONDecodeError as exc:
            return {
                "format_pass": False,
                "extraction_pass": None,
                "evidence_pass": None,
                "accepted": False,
                "grader_note": f"Broken JSON ({exc.msg}).",
            }
        expected = case_key["expected_fields"]
        hidden = case_key["hidden_fields"]
        format_pass = isinstance(parsed, dict) and set(parsed.keys()) == set(expected.keys())
        mismatches: list[str] = []
        for k, exp_v in expected.items():
            got_v = parsed.get(k)
            if type(got_v) is not type(exp_v) or got_v != exp_v:
                if k in hidden and got_v == hidden[k]:
                    mismatches.append(f"unsupported hallucination on hidden field '{k}' ({got_v!r})")
                else:
                    mismatches.append(f"field '{k}' got {got_v!r}, expected {exp_v!r}")
        extraction_pass = format_pass and len(mismatches) == 0
        return {
            "format_pass": format_pass,
            "extraction_pass": extraction_pass,
            "evidence_pass": extraction_pass,
            "accepted": extraction_pass,
            "grader_note": "ok" if extraction_pass else "; ".join(mismatches),
        }

    route_summary = {}
    attempts: list[dict] = []
    skipped_cases: list[dict] = []
    text_cases = cfg["cases"]["text"]
    image_cases = cfg["cases"]["image"]

    for rname, rdata in cfg["routes"].items():
        t_acc = 0
        t_tot = len(text_cases)
        for cid, ckey in text_cases.items():
            entry = rdata["text_results"][cid]
            grade = grade_text_attempt(entry["raw_response"], ckey)
            if grade["accepted"]:
                t_acc += 1
            attempts.append({
                "route": rname,
                "lane": "native_text",
                "case_id": cid,
                "status": "graded",
                "request_log": {
                    "template_revision": cfg["template_revision"],
                    "policy_id": policy["policy_id"],
                    "ticket_fields": ckey["record"],
                    "requested_output": "json_action_and_evidence",
                },
                "raw_response": entry["raw_response"],
                "usage_schema": rdata["usage_schema"],
                "usage": entry["usage"],
                "grade": grade,
                "observation": entry["observation"],
            })

        if rdata["native_image_eligible"]:
            i_acc = 0
            i_tot = len(image_cases)
            i_res = rdata["image_results"]
            for cid, ckey in image_cases.items():
                entry = i_res[cid]
                grade = grade_image_attempt(entry["raw_response"], ckey)
                if grade["accepted"]:
                    i_acc += 1
                asset_path = ASSETS / ckey["asset"]
                asset_digest = hashlib.sha256(asset_path.read_bytes()).hexdigest()[:16] if asset_path.exists() else "missing"
                attempts.append({
                    "route": rname,
                    "lane": "native_image",
                    "case_id": cid,
                    "status": "graded",
                    "request_log": {
                        "template_revision": cfg["template_revision"],
                        "policy_id": policy["policy_id"],
                        "image_asset": ckey["asset"],
                        "image_digest_sha256_prefix": asset_digest,
                        "requested_output": "json_label_extraction",
                    },
                    "raw_response": entry["raw_response"],
                    "usage_schema": rdata["usage_schema"],
                    "usage": entry["usage"],
                    "grade": grade,
                    "observation": entry["observation"],
                })
            if "image_total_est_usd" in rdata:
                i_usd = rdata["image_total_est_usd"]
            else:
                i_usd = sum(
                    v["input_tokens"] * rates["input"] + v["output_tokens"] * rates["output"]
                    for v in i_res.values()
                ) / 1_000_000.0
            img_label = f"{i_acc} / {i_tot}"
            img_usd_per_acc = round(i_usd / i_acc, 6) if i_acc else None
            route_skips = 0
        else:
            img_label = rdata["image_status"]
            i_usd = None
            img_usd_per_acc = None
            route_skips = len(image_cases)
            for cid, ckey in image_cases.items():
                skipped_cases.append({
                    "route": rname,
                    "lane": "native_image",
                    "case_id": cid,
                    "status": "skipped",
                    "reason": rdata.get("skip_reason", rdata["image_status"]),
                })

        route_summary[rname] = {
            "identity": rdata["identity"],
            "common_text_accepted": f"{t_acc} / {t_tot}",
            "native_image_accepted": img_label,
            "skipped_image_cases": route_skips,
            "image_total_est_usd": round(i_usd, 6) if i_usd is not None else None,
            "image_est_usd_per_accepted": img_usd_per_acc,
        }

    print("=== C10 · Choose hosted access or downloadable weights ===")
    for rname, s in route_summary.items():
        cost = s["image_est_usd_per_accepted"]
        extra = f" | img_cost/acc=${cost:.6f}" if cost is not None else f" | skipped={s['skipped_image_cases']}"
        print(f"  {rname:<8} text={s['common_text_accepted']:<5} image={s['native_image_accepted']:<16}{extra}")
    print(f"  Graded attempts: {len(attempts)} | Skipped cases: {len(skipped_cases)}")
    return {
        "chapter": "C10",
        "policy_id": policy["policy_id"],
        "template_revision": cfg["template_revision"],
        "evidence": cfg["evidence_class"],
        "routes": route_summary,
        "attempts": attempts,
        "skipped_cases": skipped_cases,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part III Local Labs (C08-C10)")
    parser.add_argument("target", choices=("c08", "c09", "c10", "all"))
    parser.add_argument("--case", type=str, default=None, help="Run a single transfer case (e.g. PN-3198)")
    parser.add_argument("--replay", type=Path, default=None, help="Write deterministic timestamp-free JSON replay output")
    args = parser.parse_args(argv)

    out: dict = {"part": "part-03", "results": {}}
    if args.target in ("c08", "all"):
        out["results"]["c08"] = run_c08()
    if args.target in ("c09", "all"):
        out["results"]["c09"] = run_c09()
    if args.target in ("c10", "all"):
        out["results"]["c10"] = run_c10(case_filter=args.case)

    if args.replay is not None:
        args.replay.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote deterministic replay -> {args.replay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
