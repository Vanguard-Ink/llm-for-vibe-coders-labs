"""Part II Local Verification Labs - Large Language Models for Vibe Coders (Nathan Tran).
100% Python 3.11+ standard library (zero external packages required).
Covers:
  c04 : Temperature scaling, top-p nucleus cutoff, renormalization & 100-point midpoint draws
  c05 : Developer vs. user instruction priority, few-shot example alignment & PN-P17 format/decision grading
  c06 : Atomic claim grounding against dated ParcelNorth records (Supported / Unestablished / Contradicted)
  c07 : Answer-only vs. Public checksheet cost per accepted result + PN-3043 / PN-3044 transfer checks
  all : Run c04..c07 and optionally write deterministic timestamp-free JSON with --replay <path>
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


def load_policy() -> dict:
    return json.loads((FIXTURES / "policy-pn-p17.json").read_text(encoding="utf-8"))


def fixture(name):
    return json.loads((FIXTURES / (name + ".json")).read_text(encoding="utf8"))


def reference(record, policy=None):
    policy = policy or load_policy()
    rules = policy["rules"]
    if [r["id"] for r in rules] != ["P17.1", "P17.2", "P17.3", "P17.4"]:
        raise ValueError("Unsupported PN-P17 rule order")
    facts = {k: record.get(k) for k in ("tracking_status", "buyer_claim", "photo_status")}

    def stop(index, branch):
        action = rules[index][branch]
        if action not in policy["allowed_actions"]:
            raise ValueError("Unknown policy action")
        return dict(action=action, rule_order=[r["id"] for r in rules[: index + 1]], facts=facts)

    if any(value is None or not str(value).strip() for value in facts.values()):
        return stop(0, "on_false")
    if facts["photo_status"] == "present":
        return stop(1, "on_true")

    def flag(name):
        facts[name] = record.get(name, False)
        if type(facts[name]) is not bool:
            raise ValueError(f"{name} must be boolean")
        return facts[name]

    if not flag("trace_open"):
        return stop(2, "on_false")
    if flag("prior_replacement"):
        return stop(3, "on_prior_replacement")
    return stop(3, "on_authorized_no_prior" if flag("reship_authorized") else "on_unauthorized_no_prior")


def evaluate_pn_p17(record):
    return reference(record)["action"]


# ==============================================================================
# C04 - TEMPERATURE, TOP-P & 100-POINT MIDPOINT DRAWS
# ==============================================================================
def decode_distribution(probs: list[float], temperature: float, top_p: float) -> list[float]:
    if temperature <= 0:
        raise ValueError("Temperature must be strictly positive")
    logits = [math.log(p) for p in probs]
    scaled = [z / temperature for z in logits]
    m = max(scaled)
    exps = [math.exp(z - m) for z in scaled]
    s = sum(exps)
    t_probs = [e / s for e in exps]

    # Sort descending, keep smallest prefix with cumulative mass >= top_p, then renormalize
    order = sorted(range(len(t_probs)), key=lambda i: -t_probs[i])
    kept: set[int] = set()
    cum = 0.0
    for idx in order:
        kept.add(idx)
        cum += t_probs[idx]
        if cum >= top_p - 1e-12:
            break
    retained = [p if i in kept else 0.0 for i, p in enumerate(t_probs)]
    r_sum = sum(retained)
    return [p / r_sum for p in retained]


def midpoint_counts(probs: list[float], n: int = 100) -> list[int]:
    edges: list[float] = []
    acc = 0.0
    for p in probs:
        acc += p
        edges.append(acc)
    counts = [0] * len(probs)
    for i in range(n):
        u = (i + 0.5) / n
        for k, edge in enumerate(edges):
            if u < edge or k == len(edges) - 1:
                counts[k] += 1
                break
    return counts


def run_c04() -> dict:
    cfg = json.loads((FIXTURES / "decoding.json").read_text(encoding="utf-8"))
    tokens = cfg["tokens"]
    action_key = cfg["action_key"]
    req = cfg["required_action"]

    def eval_list(items: list[dict]) -> list[dict]:
        rows = []
        for fx in items:
            dist = decode_distribution(fx["probs"], fx["temperature"], fx["top_p"])
            cnts = midpoint_counts(dist, 100)
            passed = sum(c for tok, c in zip(tokens, cnts) if action_key[tok] == req)
            rows.append(
                {
                    "fixture": fx["name"],
                    "temperature": fx["temperature"],
                    "top_p": fx["top_p"],
                    "final_probs": [round(p, 6) for p in dist],
                    "counts": cnts,
                    "action_passes": passed,
                }
            )
        return rows

    worked = eval_list(cfg["worked_fixtures"])
    transfer = eval_list(cfg["transfer_fixtures"])

    print("=== C04 · Why the same request can start differently ===")
    for r in worked + transfer:
        c_str = "/".join(map(str, r["counts"]))
        print(
            f"  {r['fixture']:<8} T={r['temperature']:<3} p={r['top_p']:<4} -> O/S/R/W={c_str:<11} passes={r['action_passes']}/100"
        )
    return {"chapter": "C04", "evidence": cfg["evidence_class"], "worked": worked, "transfer": transfer}


# ==============================================================================
# C05 - INSTRUCTIONS, EXAMPLES & FORMAT / DECISION GRADING
# ==============================================================================
def compact(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def grade_prompt(row, cfg, tickets, policy):
    case = row["case"]
    rule = compact(policy) if row["include_policy"] else ""
    messages = [
        {"role": "system", "content": cfg["system"]},
        {"role": "developer", "content": cfg["developer"] + "\n" + rule},
    ]
    stale = []
    for key in row["examples"]:
        ex = cfg["examples"][key]
        messages.extend(
            [
                {"role": "user", "content": compact(ex["ticket"])},
                {"role": "assistant", "content": compact({"action": ex["action"]})},
            ]
        )
        if ex["action"] != reference(ex["ticket"], policy)["action"]:
            stale.append(key)
    messages.append({"role": "user", "content": compact({"case_id": case, **tickets[case]})})
    payload = compact({"messages": messages})
    expected = reference(tickets[case], policy)["action"]
    try:
        obj = json.loads(row["raw_reply"])
    except json.JSONDecodeError:
        obj = None
    action = obj.get("action") if isinstance(obj, dict) else None
    valid = action in policy["allowed_actions"] and set(obj) == {"action"}
    return {
        **row,
        "packet": " + ".join(row["examples"]) or "Instruction only",
        "request_log": payload,
        "request_bytes": len(payload.encode("utf8")),
        "first_defect": "missing policy" if not rule else "stale example" if stale else None,
        "stale_examples": stale,
        "authored_action": action,
        "expected": expected,
        "format_pass": valid,
        "decision_pass": action == expected,
        "accepted": valid and action == expected,
    }


def run_c05(cfg=None):
    cfg = cfg if cfg is not None else fixture("prompts")
    tickets, policy = fixture("tickets"), load_policy()
    cases = {}
    for row in cfg["runs"]:
        g = grade_prompt(row, cfg, tickets, policy)
        cases.setdefault(row["case"], []).append(g)
        print(
            row["case"],
            g["packet"],
            g["first_defect"],
            g["request_bytes"],
            g["format_pass"],
            g["decision_pass"],
        )
    packets = cases.pop("PN-2841")
    return dict(
        chapter="C05",
        evidence="Compact UTF-8 JSON, authored replies",
        policy_id=policy["policy_id"],
        packets=packets,
        other_cases=cases,
        example_overhead_bytes=packets[1]["request_bytes"] - packets[0]["request_bytes"],
        transfer_pn_2912_expected=cases["PN-2912"][0]["expected"],
    )


def grade_spans(message, spans, record):
    """Human annotations specify claim values. No automatic semantic parsing."""
    cursor = 0
    claims = []
    for span in spans:
        start, end = span["start"], span["end"]
        if not (start == cursor and start < end <= len(message) and message[start:end] == span["text"]):
            raise ValueError("Spans must reconstruct the reply in order")
        cursor = end
        assertions = {span["locator"]: span["value"], **span.get("also", {})}
        evidence = {k: record.get(k) for k in assertions}
        verdict = "Supported"
        for key, want in assertions.items():
            actual = evidence[key]
            if key not in record or (actual is None and want is not None):
                verdict = "Unestablished"
            elif type(actual) is not type(want) or actual != want:
                verdict = "Contradicted"
                break
        claims.append({**span, "claim": span["text"].strip(), "observed": evidence, "verdict": verdict})
    if not spans or cursor != len(message):
        raise ValueError("Incomplete reply coverage")
    return claims


def run_c06(records=None, replays=None):
    cfg = fixture("claims")
    tickets, policy = fixture("tickets"), load_policy()
    records = cfg["records"] if records is None else records
    results = []
    for row in cfg["replays"] if replays is None else replays:
        cid, reply = row["case_id"], row["reply"]
        record = records[cid]
        claims = grade_spans(reply["message"], row["spans"], record)
        ticket = tickets[cid].copy()
        for prefix, field in [("CAR-", "tracking_status"), ("IMG-", "photo_status")]:
            ticket[field] = next(
                (v for k, v in record.items() if k.startswith(prefix) and k.endswith(".status")), None
            )
        expected = reference(ticket, policy)["action"]
        valid = set(reply) == {"action", "message"} and reply["action"] in policy["allowed_actions"]
        decision = reply.get("action") == expected
        grounded = all(c["verdict"] == "Supported" for c in claims)
        results.append(
            {
                **row,
                "ticket": ticket,
                "claims": claims,
                "key_decision": expected,
                "format_pass": valid,
                "decision_pass": decision,
                "grounded": grounded,
                "sendable": valid and decision and grounded,
            }
        )
        print(row["replay"], expected, [c["verdict"] for c in claims])
    return dict(
        chapter="C06",
        evidence="Authored spans checked against dated records",
        records=records,
        replays=results,
    )


def grade_sheet(row, ticket, require_sheet=True):
    key = reference(ticket)
    correct = row.get("proposed") == key["action"]
    order = row.get("rule_order") == key["rule_order"] if require_sheet else None
    facts = compact(row.get("facts")) == compact(key["facts"]) if require_sheet else None
    return {
        **row,
        "expected": key["action"],
        "reference": key,
        "action_pass": correct,
        "order_pass": order,
        "facts_pass": facts,
        "accepted": correct and (not require_sheet or (order and facts)),
    }


def run_c07(cfg=None):
    cfg = fixture("checksheets") if cfg is None else cfg
    tickets = fixture("tickets")
    summary, routes = {}, {}
    for name, rows in cfg["routes"].items():
        attempts = routes[name] = []
        for row in rows:
            grade = grade_sheet(row, tickets[row["case"]], name == "public_checksheet")
            if not 0 <= row.get("reasoning_tokens", 0) <= row["output_tokens"]:
                raise ValueError("Invalid reasoning detail")
            grade["estimated_usd"] = (2 * row["input_tokens"] + 8 * row["output_tokens"]) / 1_000_000
            attempts.append(grade)
        total = sum(a["estimated_usd"] for a in attempts)
        passed = sum(a["accepted"] for a in attempts)
        summary[name] = dict(
            accepted=passed,
            attempted=len(rows),
            total_est_usd=round(total, 6),
            usd_per_accepted=round(total / passed, 6) if passed else None,
        )
        print(name, summary[name])
    controls = [grade_sheet(r, tickets[r["case"]]) for r in cfg["controls"]]
    for row in controls:
        print(row["case"], row["expected"], row["action_pass"], row["order_pass"], row["facts_pass"])
    return dict(
        chapter="C07",
        evidence="Authored replay, fictional USD 2/8 per million input/output",
        routes=summary,
        attempts=routes,
        controls=controls,
        transfer_expected={k: evaluate_pn_p17(tickets[k]) for k in ("PN-3043", "PN-3044")},
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part II Local Labs (C04-C07)")
    parser.add_argument("target", choices=("c04", "c05", "c06", "c07", "all"))
    parser.add_argument(
        "--replay", type=Path, default=None, help="Write deterministic timestamp-free JSON replay output"
    )
    args = parser.parse_args(argv)

    out: dict = {"part": "part-02", "results": {}}
    if args.target in ("c04", "all"):
        out["results"]["c04"] = run_c04()
    if args.target in ("c05", "all"):
        out["results"]["c05"] = run_c05()
    if args.target in ("c06", "all"):
        out["results"]["c06"] = run_c06()
    if args.target in ("c07", "all"):
        out["results"]["c07"] = run_c07()

    if args.replay is not None:
        args.replay.write_text(
            json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n"
        )
        print(f"Wrote deterministic replay -> {args.replay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
