"""Part I Local Verification Labs — Large Language Models for Vibe Coders (Nathan Tran).
Covers:
  c01 : UTF-8 bytes, toy BPE training/encoding, tiktoken o200k_base measurements, next-token branches & loss
  c02 : 1-block hand-set GPT-2 pre-norm Transformer trace, zero-attention ablation, causal mask & cosine retrieval
  c03 : Context packet diagnostics, OpenAI Responses vs. Anthropic Messages usage pricing, retry attempt ledger
  all : Run c01, c02, and c03 in sequence and emit deterministic part-01/c03-report.json
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import unicodedata

HERE = Path(__file__).resolve().parent
FIXTURES = HERE / "fixtures"


# ==============================================================================
# C01 — TOKENS, BYTES, BPE & NEXT-TOKEN PREDICTION
# ==============================================================================
def learn_toy_bpe(corpus: list[str], merges: int = 2) -> list[tuple[tuple[int, int], int, int]]:
    """Train deterministic byte-level BPE merge ranks on the C01 toy corpus."""
    seqs = [list(seg.encode("utf-8")) for seg in corpus]
    rules: list[tuple[tuple[int, int], int, int]] = []
    next_id = 256
    for _ in range(merges):
        counts: Counter[tuple[int, int]] = Counter()
        first_seen: dict[tuple[int, int], int] = {}
        order = 0
        for s in seqs:
            for a, b in zip(s, s[1:]):
                pair = (a, b)
                counts[pair] += 1
                if pair not in first_seen:
                    first_seen[pair] = order
                    order += 1
        best_pair = min(counts.keys(), key=lambda p: (-counts[p], first_seen[p]))
        best_count = counts[best_pair]
        rules.append((best_pair, best_count, next_id))
        new_seqs = []
        for s in seqs:
            out: list[int] = []
            i = 0
            while i < len(s):
                if i + 1 < len(s) and (s[i], s[i + 1]) == best_pair:
                    out.append(next_id)
                    i += 2
                else:
                    out.append(s[i])
                    i += 1
            new_seqs.append(out)
        seqs = new_seqs
        next_id += 1
    return rules


def encode_toy_bpe(text: str, rules: list[tuple[tuple[int, int], int, int]]) -> list[int]:
    ids = list(text.encode("utf-8"))
    for pair, _, new_id in rules:
        out: list[int] = []
        i = 0
        while i < len(ids):
            if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
                out.append(new_id)
                i += 2
            else:
                out.append(ids[i])
                i += 1
        ids = out
    return ids


def softmax(logits: list[float]) -> list[float]:
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps)
    return [e / s for e in exps]


def run_c01() -> dict:
    ref = "PN-2841"
    hex_bytes = " ".join(f"{b:02x}" for b in ref.encode("utf-8"))
    rules = learn_toy_bpe(["PN-2", "PN-2", "PN-3"], merges=2)
    pn_ids = encode_toy_bpe("PN-2841", rules)
    xpn_ids = encode_toy_bpe("XPN-3", rules)

    # Unicode NFC vs NFD byte check for "Mã"
    ma_nfc = unicodedata.normalize("NFC", "Mã").encode("utf-8").hex(" ")
    ma_nfd = unicodedata.normalize("NFD", "Mã").encode("utf-8").hex(" ")

    # Optional production o200k_base measurements via tiktoken==0.12.0
    try:
        import tiktoken
    except ModuleNotFoundError as exc:
        if exc.name != "tiktoken":
            raise
        o200k_counts = {"note": "Install tiktoken==0.12.0 (requirements-labs.txt) to run live o200k_base counts."}
    else:
        try:
            enc = tiktoken.get_encoding("o200k_base")
        except Exception as exc:
            o200k_counts = {
                "note": f"o200k_base encoding unavailable offline ({type(exc).__name__}); run once with network access to cache it."
            }
        else:
            sample_obj = {"case_id": ref}
            o200k_counts = {
                "delivered_vs_space_delivered": [len(enc.encode("delivered")), len(enc.encode(" delivered"))],
                "Ma_vs_Ma_accent": [len(enc.encode("Ma PN-2841")), len(enc.encode("Mã PN-2841"))],
                "json_default_vs_compact": [
                    len(enc.encode(json.dumps(sample_obj))),
                    len(enc.encode(json.dumps(sample_obj, separators=(",", ":")))),
                ],
            }

    # Next-token prediction branches & negative log loss
    p_step1 = softmax([math.log(3.0), 0.0])
    p_carrier = softmax([math.log(4.0), 0.0])
    p_ticket = softmax([0.0, math.log(3.0)])
    loss_carrier = -math.log(p_carrier[0])
    loss_ticket = -math.log(p_ticket[0])

    result = {
        "chapter": "C01",
        "evidence": "Local calculation (toy BPE + next-token probabilities)",
        "pn_2841_hex_bytes": hex_bytes,
        "bpe_rules": [{"rank": i + 1, "pair": list(p), "count": c, "new_id": nid} for i, (p, c, nid) in enumerate(rules)],
        "pn_2841_ids": pn_ids,
        "xpn_3_ids": xpn_ids,
        "unicode_ma_bytes": {"nfc": ma_nfc, "nfd": ma_nfd},
        "o200k_base": o200k_counts,
        "next_token": {
            "open_a": [round(x, 6) for x in p_step1],
            "open_a_carrier": [round(x, 6) for x in p_carrier],
            "open_a_ticket": [round(x, 6) for x in p_ticket],
            "neg_log_loss_trace_carrier": round(loss_carrier, 6),
            "neg_log_loss_trace_ticket": round(loss_ticket, 6),
        },
    }

    print("=== C01 · From text to the next token ===")
    print(f"PN-2841 UTF-8 hex bytes : {hex_bytes}")
    print(f"PN-2841 toy BPE IDs     : {' | '.join(map(str, pn_ids))}")
    print(f"XPN-3 transfer IDs      : {' | '.join(map(str, xpn_ids))}")
    print(f"Unicode 'Mã' bytes      : NFC={ma_nfc} | NFD={ma_nfd}")
    print(f"Step 1 (Open a)         : carrier={p_step1[0]:.2f}, ticket={p_step1[1]:.2f}")
    print(f"Loss (-ln p_trace)      : carrier={loss_carrier:.6f} | ticket={loss_ticket:.6f}")
    if "note" not in o200k_counts:
        print(f"o200k_base counts       : {o200k_counts}")
    else:
        print("o200k_base counts       : (skipped — install tiktoken==0.12.0 to measure)")
    return result


# ==============================================================================
# C02 — TRANSFORMER TRACE, ATTENTION INTERVENTIONS & COSINE RETRIEVAL
# ==============================================================================
def layer_norm(row: list[float]) -> list[float]:
    mean = sum(row) / len(row)
    var = sum((x - mean) ** 2 for x in row) / len(row)
    std = math.sqrt(var)
    return [(x - mean) / std for x in row]


def gelu_tanh(x: float) -> float:
    return 0.5 * x * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * (x ** 3))))


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def cosine(a: list[float], b: list[float]) -> float:
    return dot(a, b) / (math.sqrt(dot(a, a)) * math.sqrt(dot(b, b)))


def run_c02() -> dict:
    # Exact C02 toy embeddings (6 tokens: tracking=0, scan=1, delivered=2, buyer=3, trace=4, claim=5)
    vocab_names = ["tracking", "scan", "delivered", "buyer", "trace", "claim"]
    vocab = [
        [1.0, -1.0, 0.0, -1.0],   # 0: tracking
        [0.0, 1.0, -1.0, -1.0],   # 1: scan
        [1.0, -1.0, -1.0, 0.0],   # 2: delivered
        [-2.0, 1.0, -1.0, 1.0],   # 3: buyer
        [0.0, 0.0, -1.0, 1.0],    # 4: trace
        [-1.0, 0.0, 1.0, 0.0],    # 5: claim
    ]
    pos_emb = [
        [0.0, 0.0, 1.0, 0.0],     # pos 1 -> tracking becomes (1, -1, 1, -1)
        [1.0, 0.0, 0.0, 0.0],     # pos 2 -> scan becomes (1, 1, -1, -1); buyer becomes (-1, 1, -1, 1)
        [0.0, 0.0, 0.0, 1.0],     # pos 3 -> delivered becomes (1, -1, -1, 1)
    ]

    # Hand-set MLP: selects coordinates 1 & 3 (indices 0 & 2), applies tanh-GELU, maps back into coords 2 & 4
    def mlp_update(ln_row: list[float]) -> list[float]:
        g0 = gelu_tanh(ln_row[0])
        g2 = gelu_tanh(ln_row[2])
        return [0.0, g0, 0.0, g2]

    def trace_row3(seq_ids: list[int]) -> dict:
        X = [[vocab[tok][i] + pos_emb[pos][i] for i in range(4)] for pos, tok in enumerate(seq_ids)]
        LN1 = [layer_norm(row) for row in X]
        # Projection: Q=(a,b), K=(c,d), V=(b,d) derived directly from LN1 rows
        Q3 = [LN1[2][0], LN1[2][1]]
        Ks = [[row[2], row[3]] for row in LN1]
        Vs = [[row[1], row[3]] for row in LN1]

        raw_dots = [dot(Q3, k) for k in Ks]
        scaled = [d / math.sqrt(2.0) for d in raw_dots]
        attn_w = softmax(scaled)
        mix = [sum(w * v[j] for w, v in zip(attn_w, Vs)) for j in range(2)]

        R1 = [X[2][0] + mix[0], X[2][1] + mix[1], X[2][2], X[2][3]]
        LN2 = layer_norm(R1)
        mlp = mlp_update(LN2)
        R2 = [R1[i] + mlp[i] for i in range(4)]
        LN3 = layer_norm(R2)
        logits = {name: round(dot(LN3, vec), 6) for name, vec in zip(vocab_names, vocab)}
        top_token = max(logits.items(), key=lambda kv: kv[1])[0]
        return {
            "sequence": [vocab_names[i] for i in seq_ids],
            "X3": X[2],
            "Ks": Ks,
            "Vs": Vs,
            "scaled_scores": scaled,
            "attention_weights": attn_w,
            "value_mix": mix,
            "R1": R1,
            "LN2": LN2,
            "R2": R2,
            "LN3": LN3,
            "logits": logits,
            "top_token": top_token,
            "trace_logit": dot(LN3, vocab[4]),
        }

    # Worked sequence [0, 1, 2] ("tracking", "scan", "delivered")
    main_run = trace_row3([0, 1, 2])
    # Alt trace [0, 3, 2] ("tracking", "buyer", "delivered") — C02 boundary check
    alt_run = trace_row3([0, 3, 2])

    # Zero-attention ablation (no attention update): R1_ablate = X3 = (1, -1, -1, 1)
    X3 = main_run["X3"]
    mlp_ablate = mlp_update(layer_norm(X3))  # (0, 0.841192, 0, -0.158808)
    R2_ablate = [X3[i] + mlp_ablate[i] for i in range(4)]
    LN3_ablate = layer_norm(R2_ablate)
    trace_logit_ablate = dot(LN3_ablate, vocab[4])

    scaled = main_run["scaled_scores"]
    attn_w = main_run["attention_weights"]
    mix = main_run["value_mix"]
    R1 = main_run["R1"]
    LN2 = main_run["LN2"]
    R2_full = main_run["R2"]
    LN3_full = main_run["LN3"]
    trace_logit_full = main_run["trace_logit"]

    # Attention weight vs value interventions (C02 section "Did the attention weights change, or the values?")
    q_int = [math.sqrt(2.0) * math.log(3.0), 0.0]
    k_vis = [[0.0, 1.0], [1.0, 0.0]]
    v_base = [2.0, 6.0]

    def run_int(q_vec, vals):
        sc = [dot(q_vec, k) / math.sqrt(2.0) for k in k_vis]
        ws = softmax(sc)
        return [round(w, 6) for w in ws], round(sum(w * v for w, v in zip(ws, vals)), 6)

    int_base = run_int(q_int, v_base)
    int_swap = run_int(q_int, [6.0, 2.0])
    int_flip = run_int([0.0, math.sqrt(2.0) * math.log(3.0)], v_base)
    future_raw_dot = dot(q_int, [999.0, 0.0])  # 1552.118726 (blocked by causal mask)

    # Cosine retrieval candidates
    q_ret = [1.0, 0.0]
    cos_r6 = cosine(q_ret, [4.0, 0.0])
    cos_river = cosine(q_ret, [5.0, 1.0])
    cos_r7 = cosine(q_ret, [3.0, 1.0])
    cos_r7_alt = cosine([1.0, 0.0], [7.0, 2.0])
    cos_r8_alt = cosine([1.0, 0.0], [15.0, 8.0])

    result = {
        "chapter": "C02",
        "evidence": "Local calculation (hand-set 1-block GPT-2 pre-norm toy)",
        "scaled_scores": [round(x, 6) for x in scaled],
        "attention_weights": [round(x, 6) for x in attn_w],
        "value_mix": [round(x, 6) for x in mix],
        "R1": [round(x, 6) for x in R1],
        "LN2": [round(x, 6) for x in LN2],
        "R2": [round(x, 6) for x in R2_full],
        "LN3": [round(x, 6) for x in LN3_full],
        "last_row_logits": main_run["logits"],
        "top_token": main_run["top_token"],
        "LN3_full_trace_logit": round(trace_logit_full, 6),
        "alt_trace": {
            "sequence": alt_run["sequence"],
            "value_mix": [round(x, 6) for x in alt_run["value_mix"]],
            "last_row_logits": alt_run["logits"],
            "top_token": alt_run["top_token"],
        },
        "LN3_ablate_trace_logit": round(trace_logit_ablate, 6),
        "mlp_ablate_update": [round(x, 6) for x in mlp_ablate],
        "interventions": {
            "base": {"weights": int_base[0], "mix": int_base[1]},
            "swap_values": {"weights": int_swap[0], "mix": int_swap[1]},
            "flip_query": {"weights": int_flip[0], "mix": int_flip[1]},
            "masked_future_raw_dot": round(future_raw_dot, 6),
        },
        "cosine_retrieval": {
            "ParcelNorth_r6": round(cos_r6, 6),
            "RiverParcel_r7": round(cos_river, 6),
            "ParcelNorth_r7": round(cos_r7, 6),
            "transfer_r7": round(cos_r7_alt, 6),
            "transfer_r8": round(cos_r8_alt, 6),
        },
    }

    print("=== C02 · What a Transformer does with the tokens ===")
    print(f"Scaled Q·K/sqrt(2)      : {result['scaled_scores']}")
    print(f"Attention weights       : {result['attention_weights']}")
    print(f"R1 (row 3)              : {result['R1']}")
    print(f"LN2 (row 3)             : {result['LN2']}")
    print(f"LN3 (row 3)             : {result['LN3']}")
    print(f"Last-row logits         : {result['last_row_logits']} (top={result['top_token']})")
    print(f"Alt trace (buyer@pos2)  : value_mix={result['alt_trace']['value_mix']} (top={result['alt_trace']['top_token']})")
    print(f"Full-block trace logit  : {result['LN3_full_trace_logit']:.6f}")
    print(f"Zero-attn ablation MLP  : {result['mlp_ablate_update']} -> trace logit={result['LN3_ablate_trace_logit']:.6f}")
    print(f"Interventions mix       : base={int_base[1]}, swap={int_swap[1]}, flip={int_flip[1]}")
    print(f"Cosine retrieval        : r6={cos_r6:.6f}, river={cos_river:.6f}, r7={cos_r7:.6f}")
    print(f"Cosine transfer         : r7={cos_r7_alt:.6f}, r8={cos_r8_alt:.6f}")
    return result


# ==============================================================================
# C03 — CONTEXT PACKET DIAGNOSTICS, API USAGE PRICING & RETRY COST LEDGER
# ==============================================================================
def price_responses(u: dict, rates: dict) -> float:
    det = u["input_tokens_details"]
    out_det = u["output_tokens_details"]
    if out_det["reasoning_tokens"] > u["output_tokens"]:
        raise ValueError("Malformed Responses usage: reasoning_tokens exceeds output_tokens")
    ordinary = u["input_tokens"] - det["cached_tokens"] - det["cache_write_short_tokens"] - det["cache_write_long_tokens"]
    return (
        ordinary * rates["ordinary_input"]
        + det["cached_tokens"] * rates["cache_read"]
        + det["cache_write_short_tokens"] * rates["short_write"]
        + det["cache_write_long_tokens"] * rates["long_write"]
        + u["output_tokens"] * rates["output"]
    ) / 1_000_000.0


def price_messages(u: dict, rates: dict) -> float:
    if u["thinking_tokens"] > u["output_tokens"]:
        raise ValueError("Malformed Messages usage: thinking_tokens exceeds output_tokens")
    return (
        u["input_tokens"] * rates["ordinary_input"]
        + u["cache_read_input_tokens"] * rates["cache_read"]
        + u["cache_creation_input_tokens"] * rates["short_write"]
        + u["output_tokens"] * rates["output"]
    ) / 1_000_000.0


def summarize_lane(attempts: list[dict], rates: dict) -> dict:
    ord_usd = sum(a["ordinary"] * rates["ordinary_input"] for a in attempts) / 1_000_000.0
    read_usd = sum(a["cache_read"] * rates["cache_read"] for a in attempts) / 1_000_000.0
    out_usd = sum(a["output"] * rates["output"] for a in attempts) / 1_000_000.0
    total = ord_usd + read_usd + out_usd
    accepted_cases = sorted({a["case"] for a in attempts if a["grade"] == "Pass"})
    n_att = len(attempts)
    n_acc = len(accepted_cases)
    return {
        "ordinary_input_usd": round(ord_usd, 5),
        "cache_read_usd": round(read_usd, 5),
        "generated_output_usd": round(out_usd, 5),
        "total_usd": round(total, 5),
        "attempts": n_att,
        "unique_accepted": n_acc,
        "cost_per_attempt": round(total / n_att, 5),
        "cost_per_accepted_ticket": round(total / n_acc, 5) if n_acc else None,
    }


def run_c03(write_report: bool = True) -> dict:
    data = json.loads((FIXTURES / "usage.json").read_text(encoding="utf-8"))
    rates = data["rate_card_usd_per_1m"]
    shapes = data["provider_usage_shapes"]

    resp_usd = price_responses(shapes["openai_responses"], rates)
    msg_usd = price_messages(shapes["anthropic_messages"], rates)

    # Verify malformed controls (801 > 800) are rejected cleanly
    malformed_rejected = 0
    bad_r = json.loads(json.dumps(shapes["openai_responses"]))
    bad_r["output_tokens_details"]["reasoning_tokens"] = 801
    try:
        price_responses(bad_r, rates)
    except ValueError:
        malformed_rejected += 1
    bad_m = json.loads(json.dumps(shapes["anthropic_messages"]))
    bad_m["thinking_tokens"] = 801
    try:
        price_messages(bad_m, rates)
    except ValueError:
        malformed_rejected += 1

    base_sum = summarize_lane(data["attempt_ledger"]["baseline"], rates)
    rew_sum = summarize_lane(data["attempt_ledger"]["rewrite"], rates)

    result = {
        "chapter": "C03",
        "evidence": data["evidence_class"],
        "packets": data["packet_diagnostics"],
        "provider_pricing_usd": {
            "openai_responses": round(resp_usd, 5),
            "anthropic_messages": round(msg_usd, 5),
            "malformed_controls_rejected": malformed_rejected,
        },
        "lanes": {"baseline": base_sum, "rewrite": rew_sum},
    }

    if write_report:
        out_path = HERE / "c03-report.json"
        out_path.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8", newline="\n")

    print("=== C03 · What fits in the context window? ===")
    print(f"OpenAI Responses est.   : ${resp_usd:.5f} | Anthropic Messages est.: ${msg_usd:.5f} (malformed rejected: {malformed_rejected}/2)")
    print(f"Baseline (field record) : total=${base_sum['total_usd']:.5f} | {base_sum['unique_accepted']}/3 accepted | ${base_sum['cost_per_accepted_ticket']:.5f}/accepted")
    print(f"Rewrite  (compact)      : total=${rew_sum['total_usd']:.5f} | {rew_sum['unique_accepted']}/3 accepted | ${rew_sum['cost_per_accepted_ticket']:.5f}/accepted")
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Part I Local Labs (C01-C03)")
    parser.add_argument("target", choices=("c01", "c02", "c03", "all"))
    args = parser.parse_args(argv)
    if args.target in ("c01", "all"):
        run_c01()
    if args.target in ("c02", "all"):
        run_c02()
    if args.target in ("c03", "all"):
        run_c03()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
