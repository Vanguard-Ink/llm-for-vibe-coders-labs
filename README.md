# Large Language Models for Vibe Coders · Reader Labs

Run the local companion exercises for Nathan Tran’s *Large Language Models for Vibe Coders* (AI Engineering Series, Book 01). Clone the repository with `git clone https://github.com/Vanguard-Ink/llm-for-vibe-coders-labs.git` or download and extract its ZIP. Keep all three part folders together so Part III can read the Part II policy. [Companion repository](https://github.com/Vanguard-Ink/llm-for-vibe-coders-labs)

Use **Python 3.11 or later**. The labs require **zero API keys** and make no inference calls. Parts II and III use only the standard library. Install `tiktoken==0.12.0` for Part I’s real tokenizer counts. The package install and first use of `o200k_base` and `cl100k_base` may download public files. Once cached, the labs can run offline.

## Second Edition labs (Version 2)

Use this Version 2 checkout to reproduce the Second Edition results.

- C01 logs both encoders. C03 measures four UTF-8 strings joined by blank lines. The packet checker recognizes the supplied phrases. The attempt ledger uses separate simulated billing counters. Usage shapes include local reconciliation fields, not live provider responses.
- C05 serializes a sorted compact JSON message array inside a request object. The two demonstrations add 523 bytes for PN-2841. PN-2912 isolates a stale example and a missing policy.
- C06 checks human-written claim spans using half-open character offsets. New wording requires a human annotation. C07 checks the action, the rules visited before stopping and the exact facts read. C10 loads the same tickets and decision function.
- C09 reads PNG headers. Its hypothetical resize and pricing grid do not send any image. C10 directly reads CASE REFERENCE, DEPOT and SERVICE in the authored replay contract. Masked depot requires JSON null. SERVICE must be GROUND. Use `python part-03/labs.py c10 --legacy-images` to grade the unchanged first-edition image replies. Neither eligible route passes any legacy image.
- For all three runners, `all --replay <path>` saves the deterministic report. See `verified-outputs/` for the local reference runs. Counts describe these authored examples only.

## Quick start

Run either block from the repository root.

### Windows PowerShell

```powershell
python --version
python -m venv .venv
$py = (Resolve-Path .\.venv\Scripts\python.exe).Path
& $py -m pip install -r part-01/requirements-labs.txt
Push-Location part-01
& $py -B labs.py all
Pop-Location
```

Use `& $py` in place of `python` in the command table.

### macOS and Linux

```bash
python3 --version
python3 -m venv .venv
lab_python="$PWD/.venv/bin/python"
"$lab_python" -m pip install -r part-01/requirements-labs.txt
(cd part-01 && "$lab_python" -B labs.py all)
```

Use `"$lab_python"` in place of `python` in the command table.

## Lab commands

Change to the directory in the first column before running a command. Relative replay paths resolve from that directory.

| Part and directory | Command | Exercises |
| --- | --- | --- |
| I · `part-01` | `python -B labs.py all` | Run C01–C03 and write `c03-report.json`. |
| I · `part-01` | `python -B labs.py c01` | UTF-8, toy BPE, tokenizer counts, and next-token loss. |
| I · `part-01` | `python -B labs.py c02` | Decoder trace, attention ablation, and cosine retrieval. |
| I · `part-01` | `python -B labs.py c03` | Context diagnostics, usage estimates, and retry costs. |
| II · `part-02` | `python -B labs.py all --replay part-ii.json` | Run C04–C07. |
| II · `part-02` | `python -B labs.py c04` | Temperature, top-p, and midpoint sampling. |
| II · `part-02` | `python -B labs.py c05 --replay prompt-replay.json` | Instructions, examples, and policy decisions. |
| II · `part-02` | `python -B labs.py c06 --replay claim-replay.json` | Ground claims in dated records. |
| II · `part-02` | `python -B labs.py c07 --replay reasoning-replay.json` | Compare costs per accepted result. |
| III · `part-03` | `python -B labs.py all --replay part-iii.json` | Run C08–C10. |
| III · `part-03` | `python -B labs.py c08` | Step through SGD and rank-one LoRA. |
| III · `part-03` | `python -B labs.py c09 --replay vision-replay.json` | Grade extraction and abstention against the label keys. |
| III · `part-03` | `python -B labs.py c10 --replay capstone-a.json` | Run the four-route capstone replay. |
| III · `part-03` | `python -B labs.py c10 --replay capstone-b.json` | Repeat the replay for a byte comparison. |
| III · `part-03` | `python -B labs.py c10 --case PN-3198 --replay transfer.json` | Check the capstone transfer case. |

The two capstone replays should have identical bytes. Reports describe local calculations, authored replies, and fictional cost estimates.

The C09 label PNGs are 2,016 × 1,344 pixels. The book’s 384-visual-token example uses a 672 × 448 input with 28-pixel cells.

## Verify the worked results

From the repository root, run `python -m unittest discover -s tests -v` with your environment’s interpreter. To run the same checks under pytest, install it with `python -m pip install pytest` and run `python -m pytest -q`.
