"""Part II Local Verification Labs — Large Language Models for Vibe Coders (Nathan Tran).
100% Python 3.12+ standard library (zero external packages required).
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


def evaluate_pn_p17(record: dict) -> str:
    """Deterministic PN-P17 reference decision engine (P17.1 -> P17.2 -> P17.3 -> P17.4)."""
    if record.get("photo_status") is None or record.get("tracking_status") is None:
        return "ask_evidence"
    if record["photo_status"] == "present":
        return "human_review"
    if not record.get("trace_open", False):
        return "trace"
    if record.get("prior_replacement", False):
        return "human_review"
    if record.get("reship_authorized", False):
        return "reship"
    return "monitor_trace"


# ==============================================================================
# C04 — TEMPERATURE, TOP-P & 100-POINT MIDPOINT DRAWS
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
        print(f"  {r['fixture']:<8} T={r['temperature']:<3} p={r['top_p']:<4} -> O/S/R/W={c_str:<11} passes={r['action_passes']}/100")
    return {"chapter": "C04", "evidence": cfg["evidence_class"], "worked": worked, "transfer": transfer}


# ==============================================================================
# C05 — INSTRUCTIONS, EXAMPLES & FORMAT / DECISION GRADING
# ==============================================================================
def run_c05() -> dict:
    policy = load_policy()
    pn_2841 = {"case_id": "PN-2841", "tracking_status": "delivered", "photo_status": "none", "trace_open": False}
    expected = evaluate_pn_p17(pn_2841)  # "trace"

    packets = [
        {
            "packet": "Instruction only",
            "reply": {"action": "trace", "extra_note": "unexpected_key"},
            "request_bytes": 953,
        },
        {
            "packet": "E17-A + E17-B",
            "reply": {"action": "trace"},
            "request_bytes": 1505,
        },
        {
            "packet": "E16-A + E17-B",
            "reply": {"action": "reship"},
            "request_bytes": 1506,
        },
    ]

    graded = []
    for pkt in packets:
        rep = pkt["reply"]
        fmt_ok = set(rep.keys()) == {"action"} and rep["action"] in policy["allowed_actions"]
        dec_ok = rep.get("action") == expected
        graded.append(
            {
                "packet": pkt["packet"],
                "authored_action": rep["action"],
                "format_pass": fmt_ok,
                "decision_pass": dec_ok,
                "request_bytes": pkt["request_bytes"],
            }
        )

    pn_2912 = {
        "case_id": "PN-2912",
        "tracking_status": "delivered",
        "photo_status": "none",
        "trace_open": False,
        "prior_replacement": False,
        "reship_authorized": True,
    }
    transfer_action = evaluate_pn_p17(pn_2912)  # still "trace" because P17.3 runs before P17.4!

    print("=== C05 · Give instructions and examples distinct jobs ===")
    for g in graded:
        print(
            f"  {g['packet']:<18} action={g['authored_action']:<7} "
            f"format={'pass' if g['format_pass'] else 'fail'} / decision={'pass' if g['decision_pass'] else 'fail'} "
            f"bytes={g['request_bytes']}"
        )
    example_overhead = graded[1]["request_bytes"] - graded[0]["request_bytes"]
    print(f"  Example overhead: {example_overhead} bytes | PN-2912 -> {transfer_action}")
    return {
        "chapter": "C05",
        "evidence": "Authored replay graded against PN-P17",
        "policy_id": policy["policy_id"],
        "packets": graded,
        "example_overhead_bytes": example_overhead,
        "transfer_pn_2912_expected": transfer_action,
    }


# ==============================================================================
# C06 — ATOMIC CLAIM GROUNDING
# ==============================================================================
def run_c06() -> dict:
    records = {
        "PN-2841": {"CAR-2841@2.status": "delivered", "CAR-2841@2.location": None, "IMG-2841@2.status": "none"},
        "PN-2870": {"CAR-2870@2.status": "delivered", "IMG-2870@2.status": None},
        "PN-2864": {"CAR-2864@2.status": "delivered", "CAR-2864@2.scan_local": "14:05", "IMG-2864@3.status": "present", "IMG-2864@3.scene": None},
    }
    replays = [
        {
            "replay": "R6-clean",
            "case_id": "PN-2841",
            "key_decision": "trace",
            "claims": [
                {"claim": "Scan says delivered", "locator": "CAR-2841@2.status", "verdict": "Supported"},
                {"claim": "No delivery photo on file", "locator": "IMG-2841@2.status", "verdict": "Supported"},
            ],
            "change": "Send the supported report.",
        },
        {
            "replay": "R6-porch",
            "case_id": "PN-2841",
            "key_decision": "trace",
            "claims": [
                {"claim": "Scan says delivered", "locator": "CAR-2841@2.status", "verdict": "Supported"},
                {"claim": "Scan places it at porch", "locator": "CAR-2841@2.location", "verdict": "Unestablished"},
                {"claim": "Photo is on file", "locator": "IMG-2841@2.status", "verdict": "Contradicted"},
            ],
            "change": "Remove the location and correct the photo statement.",
        },
        {
            "replay": "R6-gap",
            "case_id": "PN-2870",
            "key_decision": "ask_evidence",
            "claims": [
                {"claim": "Scan says delivered", "locator": "CAR-2870@2.status", "verdict": "Supported"},
                {"claim": "Photo status unknown", "locator": "IMG-2870@2.status", "verdict": "Supported"},
            ],
            "change": "Ask for photo status. Withhold a trace-or-review decision.",
        },
        {
            "replay": "R6-transfer",
            "case_id": "PN-2864",
            "key_decision": "human_review",
            "claims": [
                {"claim": "Delivered at 14:05", "locator": "CAR-2864@2.scan_local", "verdict": "Supported"},
                {"claim": "Photo is on file", "locator": "IMG-2864@3.status", "verdict": "Supported"},
                {"claim": "Parcel at side door", "locator": "IMG-2864@3.scene", "verdict": "Unestablished"},
            ],
            "change": "Withhold unsupported photo interpretation and route for review.",
        },
    ]

    print("=== C06 · Catch unsupported claims in a fluent reply ===")
    for r in replays:
        verdicts = [c["verdict"] for c in r["claims"]]
        print(f"  {r['replay']:<12} decision={r['key_decision']:<13} verdicts={verdicts}")
    return {"chapter": "C06", "evidence": "Authored replay graded against dated records", "records": records, "replays": replays}


# ==============================================================================
# C07 — REASONING ROUTES & COST PER ACCEPTED RESULT
# ==============================================================================
def run_c07() -> dict:
    # Fictional rates: $2/1M input, $8/1M billed output (reasoning tokens nested inside output_tokens)
    in_rate, out_rate = 2.0 / 1_000_000.0, 8.0 / 1_000_000.0

    pn_2841 = {"tracking_status": "delivered", "photo_status": "none", "trace_open": False}
    pn_3042 = {"tracking_status": "delivered", "photo_status": "none", "trace_open": True, "prior_replacement": True, "reship_authorized": True}
    pn_3043 = {"tracking_status": "delivered", "photo_status": "none", "trace_open": True, "prior_replacement": False, "reship_authorized": True}
    pn_3044 = {"tracking_status": "delivered", "photo_status": "none", "trace_open": True, "prior_replacement": False, "reship_authorized": False}

    routes = {
        "answer_only": [
            {"case": "PN-2841", "proposed": "trace", "expected": evaluate_pn_p17(pn_2841), "input_tokens": 160, "output_tokens": 30},
            {"case": "PN-3042", "proposed": "reship", "expected": evaluate_pn_p17(pn_3042), "input_tokens": 160, "output_tokens": 30},
        ],
        "public_checksheet": [
            {"case": "PN-2841", "proposed": "trace", "expected": evaluate_pn_p17(pn_2841), "input_tokens": 184, "output_tokens": 40},
            {"case": "PN-3042", "proposed": "human_review", "expected": evaluate_pn_p17(pn_3042), "input_tokens": 200, "output_tokens": 80, "reasoning_tokens": 48},
        ],
    }

    summary = {}
    for rname, attempts in routes.items():
        for attempt in attempts:
            attempt["estimated_usd"] = round(attempt["input_tokens"] * in_rate + attempt["output_tokens"] * out_rate, 6)
        total_usd = sum(a["estimated_usd"] for a in attempts)
        acc = sum(1 for a in attempts if a["proposed"] == a["expected"])
        summary[rname] = {
            "accepted": acc,
            "attempted": len(attempts),
            "total_est_usd": round(total_usd, 6),
            "usd_per_accepted": round(total_usd / acc, 6) if acc else None,
        }

    print("=== C07 · When a reasoning model earns its place ===")
    for rname, s in summary.items():
        print(f"  {rname:<18} {s['accepted']}/{s['attempted']} accepted | total=${s['total_est_usd']:.6f} | ${s['usd_per_accepted']:.6f}/accepted")
    transfer_expected = {"PN-3043": evaluate_pn_p17(pn_3043), "PN-3044": evaluate_pn_p17(pn_3044)}
    for case, action in transfer_expected.items():
        print(f"  {case} -> {action}")
    return {
        "chapter": "C07",
        "evidence": "Authored replay + fictional rate card ($2/$8 per 1M)",
        "routes": summary,
        "attempts": routes,
        "transfer_expected": transfer_expected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part II Local Labs (C04-C07)")
    parser.add_argument("target", choices=("c04", "c05", "c06", "c07", "all"))
    parser.add_argument("--replay", type=Path, default=None, help="Write deterministic timestamp-free JSON replay output")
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
        args.replay.write_text(json.dumps(out, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        print(f"Wrote deterministic replay -> {args.replay}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
