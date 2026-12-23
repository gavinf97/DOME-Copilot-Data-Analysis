"""Three-judge study: smoke test, pilot, stage 1, stage 2 and the AlphaFold rerun scoring.

Judges, all small and fast tiers through OpenRouter, each pinned to one endpoint: DeepSeek V4 Flash (dsflash),
GPT-5.6 Luna (luna) and GLM 5.3 Flash (glmflash). Ledger stages are named flash_<stage>.

  python run.py estimate      # cost estimate from measured token counts, no calls: cost_estimate_flash.md
  python run.py smoke         # 3 tiny calls: checks that each pinned endpoint takes its settings
  python run.py pilot         # 3 of Gavin's 30 papers, prototype vs human, one order, 9 calls + gate
  python run.py stage1        # Gavin's 30: prototype and final system vs human, both orders + gate
  python run.py stage2        # the held-out papers, final system vs human, one random order each
  python run.py rerun         # results/rerun/run_01.json to run_10.json against the expert AlphaFold 2 entry

Final-system outputs that are the relevance gate's refusal are not judged. Each stage refuses to start unless
the gate before it passed. Every call goes through spend.call. Resumable: a call already in verdicts.csv or
failures.csv is never made again.
"""

import csv
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402
import prompts  # noqa: E402
import spend  # noqa: E402

SEED = 20261221
WORKERS_PER_JUDGE = 8  # API calls are cheap to keep in flight; groups are per (judge, paper)
# New OpenRouter accounts are limited to 20 requests per minute for GPT-5.6 Luna; keep starts 3.2 s apart.
MIN_INTERVAL_S = {"luna": 3.2}
_throttle_lock = threading.Lock()
_last_start = {}


def _throttle(judge: str) -> None:
    gap = MIN_INTERVAL_S.get(judge, 0.0)
    if gap <= 0:
        return
    with _throttle_lock:
        wait = _last_start.get(judge, 0.0) + gap - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        _last_start[judge] = time.monotonic()


# DeepSeek V4.1 Flash 1214 with low reasoning (ds41low) replaced DeepSeek V4 Flash with reasoning off (dsflash) on
# 23 Dec 2026; the dsflash verdicts are in archive/superseded_dsflash_v4_2026-12-23 and their ledger rows stay.
JUDGE_NAMES = ("ds41low", "luna", "glmflash")
# In Gavin's rating TSV the human side of these two papers is another paper's text. Their prototype comparison
# uses the paper's own registry entry as the human side, the same source the final-system comparison uses.
MISJOINED_HUMAN = {"PMC2752621", "PMC3967921"}
DATA = common.DATA
RES = spend.RESULTS
RAW = RES / "raw_replies"
VERDICTS = RES / "verdicts.csv"
FAILURES = RES / "failures.csv"
TSV = DATA / "Human_30_Copilot_vs_Human_Evaluations_Interface/evaluation_results.tsv"
HUMAN258 = DATA / "DOME_Registry_Human_Reviews_258_20260205.json"
V2_DIR = DATA / "Copilot_Processed_Datasets_JSON/Copilot_222_v2_Processed_2026-03-02"
# Final-system drafts made with the relevance gate switched off, for the papers the gate refused (rerun/gate_off_runs.py)
GATE_OFF_DIR = Path(__file__).resolve().parents[1] / "results" / "gate_off"
META = DATA / "Datasets_Metadata/DOME_Registry_222_Metadata.tsv"
AF_DIR = DATA / "AlphaFold2_Copilot_v2_vs_Human_Evaluation/30_Evaluation_Source_JSONs_Human_and_Copilot_Including_PDFs/PMC8371605"
RERUN_DIR = DATA / "Revision_2026/results/rerun"
AF_PMCID = "PMC8371605"
RERUN_RESERVE = 1.00  # kept back during stage 2 for the rerun scoring
QUESTIONS = common.questions()
VERDICT_FIELDS = ["stage", "judge", "route", "provider", "model", "comparison", "pmcid", "order", "field",
                  "verdict_raw", "verdict", "unsupported_human", "unsupported_copilot", "reason", "paper_cut"]
GAVIN = {"A_Better": "HUMAN_BETTER", "B_Better": "COPILOT_BETTER", "Tie_High": "TIE_HIGH", "Tie_Low": "TIE_LOW"}
_write = threading.Lock()


# ---------------------------------------------------------------- data

def papers222() -> list[str]:
    with META.open() as handle:
        return sorted(r["pmcid"] for r in csv.DictReader(handle, delimiter="\t"))


def gavin_rows() -> list[dict]:
    with TSV.open() as handle:
        return [r for r in csv.DictReader(handle, delimiter="\t") if not r["Field"].startswith("publication/")]


def thirty() -> list[str]:
    return sorted({r["PMCID"] for r in gavin_rows()})


def orders() -> dict[str, str]:
    """The random side for each paper: HA puts the human answer in A, HB in B. Seed 20261221."""
    rng = random.Random(SEED)
    return {p: rng.choice(["HA", "HB"]) for p in papers222()}


def pilot_papers() -> list[str]:
    return sorted(random.Random(SEED).sample(thirty(), 3))


_human = {}


def human_canonical(pmcid: str) -> dict[str, str]:
    if not _human:
        for entry in json.loads(HUMAN258.read_text()):
            p = entry["publication"].get("pmcid")
            if isinstance(p, str) and p.strip():
                _human[p.strip()] = {f: _str(entry.get(f.split("/")[0], {}).get(f.split("/")[1])) for f in common.FIELDS}
    return _human[pmcid]


def _str(value) -> str:
    return "" if value is None else str(value)


def tsv_sides(pmcid: str) -> tuple[dict[str, str], dict[str, str]]:
    """The human and prototype answers exactly as Gavin saw them in the rating interface."""
    rows = [r for r in gavin_rows() if r["PMCID"] == pmcid]
    return {r["Field"]: r["Value_A_Human"] for r in rows}, {r["Field"]: r["Value_B_Copilot"] for r in rows}


def sides(comparison: str, pmcid: str) -> tuple[dict[str, str], dict[str, str]]:
    """(human, copilot) answers for a comparison."""
    if comparison == "v0_vs_human":
        human, copilot = tsv_sides(pmcid)
        if pmcid in MISJOINED_HUMAN:
            human = human_canonical(pmcid)
        return human, copilot
    if comparison == "v2_vs_human":
        if pmcid in set(gate_rejected()):
            path = GATE_OFF_DIR / f"{pmcid}.json"
            if not path.exists():
                raise FileNotFoundError(f"no gate-off draft for {pmcid}")
            return human_canonical(pmcid), common.answers(path)
        return human_canonical(pmcid), common.answers(V2_DIR / f"{pmcid}.json")
    if comparison == "v2_vs_expert":
        return common.answers(AF_DIR / f"{AF_PMCID}_human.json"), common.answers(V2_DIR / f"{AF_PMCID}.json")
    if comparison.startswith("rerun"):
        run = comparison.split("_")[0][len("rerun"):]
        return common.answers(AF_DIR / f"{AF_PMCID}_human.json"), common.answers(RERUN_DIR / f"run_{run}.json")
    raise ValueError(comparison)


def build(comparison: str, pmcid: str, order: str) -> tuple[str, str, bool]:
    human, copilot = sides(comparison, pmcid)
    human = {f: common.plain(human.get(f, "")) for f in common.FIELDS}
    copilot = {f: common.plain(copilot.get(f, "")) for f in common.FIELDS}
    a, b = (human, copilot) if order == "HA" else (copilot, human)
    paper, cut = common.paper_text(pmcid, "registry")
    paper_part, rest_part = prompts.judge_parts(paper, QUESTIONS, a, b)
    return paper_part, rest_part, cut


# ---------------------------------------------------------------- calls per stage

def gate_rejected() -> list[str]:
    """Papers whose final-system output is the relevance gate's refusal. Their final-system pairs are not judged."""
    return [p for p in papers222()
            if any("Not a relevant AI or machine learning publication" in v for v in common.answers(V2_DIR / f"{p}.json").values())]


def stage2_papers() -> list[str]:
    """The papers outside Gavin's 30, minus gate refusals, in a seeded random order."""
    rejected, thirty_set = set(gate_rejected()), set(thirty())
    papers = [p for p in papers222() if p not in thirty_set and p not in rejected]
    random.Random(SEED).shuffle(papers)
    return papers


def rerun_files() -> list[Path]:
    return sorted(RERUN_DIR.glob("run_[0-9][0-9].json"))


def stage_calls(kind: str) -> list[tuple[str, str, str, str]]:
    """(judge, comparison, pmcid, order), grouped so that one paper's calls for one judge are adjacent."""
    o = orders()
    flip = {"HA": "HB", "HB": "HA"}
    rejected = set(gate_rejected())
    out = []
    if kind == "pilot":
        for p in pilot_papers():
            for j in JUDGE_NAMES:
                out.append((j, "v0_vs_human", p, o[p]))
    elif kind == "stage1":
        for p in thirty():
            for j in JUDGE_NAMES:
                out += [(j, "v0_vs_human", p, o[p]), (j, "v0_vs_human", p, flip[o[p]])]
                if p not in rejected:
                    out += [(j, "v2_vs_human", p, o[p]), (j, "v2_vs_human", p, flip[o[p]])]
    elif kind == "stage2":
        for p in stage2_papers():
            for j in JUDGE_NAMES:
                out.append((j, "v2_vs_human", p, o[p]))
    elif kind == "gateoff":
        thirty_set = set(thirty())
        for p in gate_rejected():
            for j in JUDGE_NAMES:
                out.append((j, "v2_vs_human", p, o[p]))
                if p in thirty_set:
                    out.append((j, "v2_vs_human", p, flip[o[p]]))
    elif kind == "rerun":
        for path in rerun_files():
            run = path.stem.split("_")[1]
            side = random.Random(f"{SEED}-{run}").choice(["HA", "HB"])
            for j in JUDGE_NAMES:
                out.append((j, f"rerun{run}_vs_expert", AF_PMCID, side))
    return out


def done_keys() -> set[tuple[str, str, str, str]]:
    keys = set()
    for path in (VERDICTS, FAILURES):
        if path.exists():
            with path.open() as handle:
                for r in csv.DictReader(handle):
                    keys.add((r["judge"], r["comparison"], r["pmcid"], r["order"]))
    return keys


def validate(text: str):
    data = common.parse_json(text or "")
    if not isinstance(data, dict):
        return None
    fields = data.get("fields") if isinstance(data.get("fields"), dict) else {}
    # GLM 5.3 Flash sometimes closes the "fields" object after the first field and puts the rest at top level.
    fields = dict(fields)
    for field in common.FIELDS:
        if field not in fields and isinstance(data.get(field), dict):
            fields[field] = data[field]
    out = {}
    for field in common.FIELDS:
        item = fields.get(field)
        if not isinstance(item, dict) or item.get("verdict") not in prompts.JUDGE_VERDICTS:
            return None
        flags = []
        for side in ("unsupported_A", "unsupported_B"):
            value = item.get(side)
            if isinstance(value, str) and value.lower() in ("true", "false"):
                value = value.lower() == "true"
            if not isinstance(value, bool):
                value = False  # a missing flag is read as not flagged
            flags.append(value)
        out[field] = (item["verdict"], flags[0], flags[1], str(item.get("reason", ""))[:300])
    return out


def _append_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with _write:
        new = not path.exists()
        with path.open("a", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            if new:
                writer.writeheader()
            writer.writerows(rows)



def one_call(stage: str, judge: str, comparison: str, pmcid: str, order: str) -> str:
    paper_part, rest_part, cut = build(comparison, pmcid, order)
    folder = RAW / stage / judge
    folder.mkdir(parents=True, exist_ok=True)
    result = None
    for attempt in range(1, 5):  # retry parse failures and HTTP 429 rate limits, with backoff
        rest = rest_part if attempt == 1 else rest_part + prompts.RETRY_NOTE
        _throttle(judge)
        result = spend.call(stage, judge, prompts.JUDGE_SYSTEM, paper_part, rest, paper=pmcid,
                            comparison=comparison, order=order, attempt_label=str(attempt), validate=validate)
        (folder / f"{comparison}__{pmcid}__{order}__a{attempt}.json").write_text(
            json.dumps({"text": result["text"], "row": result["row"]}, ensure_ascii=False, indent=1))
        if result["status"] == "ok":
            break
        note = str(result["row"].get("note", ""))
        if result["status"] == "parse_fail":
            continue
        if result["status"] == "http_error" and ("429" in note or "rate limit" in note.lower()):
            time.sleep(min(20.0, 6.0 * attempt))
            continue
        break
    if result["status"] == "ok":
        human_is_a = order == "HA"
        mapping = {"A_BETTER": "HUMAN_BETTER" if human_is_a else "COPILOT_BETTER",
                   "B_BETTER": "COPILOT_BETTER" if human_is_a else "HUMAN_BETTER",
                   "TIE_HIGH": "TIE_HIGH", "TIE_LOW": "TIE_LOW"}
        row = result["row"]
        rows = []
        for field, (verdict, ua, ub, reason) in result["parsed"].items():
            rows.append({"stage": stage, "judge": judge, "route": result["route"], "provider": row.get("provider", ""),
                         "model": row.get("model", ""), "comparison": comparison, "pmcid": pmcid, "order": order,
                         "field": field, "verdict_raw": verdict, "verdict": mapping[verdict],
                         "unsupported_human": ua if human_is_a else ub,
                         "unsupported_copilot": ub if human_is_a else ua, "reason": reason, "paper_cut": cut})
        _append_csv(VERDICTS, VERDICT_FIELDS, rows)
    else:
        _append_csv(FAILURES, ["stage", "judge", "comparison", "pmcid", "order", "status", "note"],
                    [{"stage": stage, "judge": judge, "comparison": comparison, "pmcid": pmcid, "order": order,
                      "status": "parse_failed" if result["status"] == "parse_fail" else result["status"],
                      "note": str(result["row"].get("note", ""))[:200]}])
    return result["status"]


def run_calls(stage: str, calls: list[tuple]) -> dict:
    """Run calls with WORKERS_PER_JUDGE workers per judge. One (judge, paper) group runs in order in one
    worker, so the second and later calls on a paper can reuse the provider's cache of the first."""
    done = done_keys()
    groups: dict[tuple[str, str], list[tuple]] = {}
    for c in calls:
        if c not in done:
            groups.setdefault((c[0], c[2]), []).append(c)
    counts = {"ok": 0, "parse_fail": 0, "http_error": 0, "skipped": len(calls) - sum(len(g) for g in groups.values())}

    def work(group):
        return [one_call(stage, *c) for c in group]

    pools = {j: ThreadPoolExecutor(max_workers=WORKERS_PER_JUDGE) for j in sorted({k[0] for k in groups})}
    aborted = None
    try:
        futures = [pools[k[0]].submit(work, g) for k, g in groups.items()]
        for future in as_completed(futures):
            try:
                for status in future.result():
                    counts[status] = counts.get(status, 0) + 1
            except spend.Abort as exc:
                aborted = str(exc)
    finally:
        for pool in pools.values():
            pool.shutdown(wait=True)
    if aborted:
        print(json.dumps({"stage": stage, "counts": counts, "aborted": aborted}), flush=True)
        raise SystemExit(f"ABORT: {aborted}")
    return counts


# ---------------------------------------------------------------- estimates and gates

def _chars(comparison: str, pmcid: str, order: str) -> int:
    paper_part, rest_part, _ = build(comparison, pmcid, order)
    return len(prompts.JUDGE_SYSTEM) + len(paper_part) + len(rest_part)


def estimate() -> None:
    """Estimate from measured token counts. The stopped run with larger models measured, on the same stage 1
    prompts, characters per prompt token and output tokens per call for each model family; the flash judges
    are priced with those counts."""
    family = {"ds41low": "deepseek", "dsflash": "deepseek", "luna": "terra", "glmflash": "glm"}
    old = [r for r in spend.ledger() if r["stage"] == "stage1" and r["status"] == "ok"]
    cpt, out_tok = {}, {}
    for j, fam in family.items():
        rows = [r for r in old if r["judge"] == fam]
        chars = sum(_chars(r["comparison"], r["paper"], r["order"]) for r in rows)
        cpt[j] = chars / sum(int(r["prompt_tokens"]) for r in rows)
        out_tok[j] = sum(int(r["completion_tokens"]) for r in rows) / len(rows)
    per_call = {}
    lines = ["# Cost estimate for the flash-tier judges (no API calls)", "",
             "Token counts measured on the same stage 1 prompts in the stopped run with larger models of the same families: "
             + ", ".join(f"{j} {cpt[j]:.2f} characters per prompt token and {out_tok[j]:,.0f} output tokens per call" for j in JUDGE_NAMES)
             + ". Prices in USD per million tokens (input, cached input, output) at the pinned OpenRouter endpoints, read from "
             "openrouter.ai/api/v1/models/<model>/endpoints on 21 Dec 2026: "
             + "; ".join(f"{j} {spend.JUDGES[j]['model']} on {spend.JUDGES[j]['endpoint']}: {spend.JUDGES[j]['price']['in'] * 1e6:g}, "
                         f"{spend.JUDGES[j]['price']['hit'] * 1e6:g}, {spend.JUDGES[j]['price']['out'] * 1e6:g}" for j in JUDGE_NAMES) + ".",
             "", "No cache assumed (upper bound). Gate refusals are not judged. Paper text cut at 200,000 characters.", "",
             "| Stage | Judge | Calls | Mean prompt tokens | USD |", "|---|---|---|---|---|"]
    total = 0.0
    calls_by_stage = {k: stage_calls(k) for k in ("pilot", "stage1", "stage2")}
    calls_by_stage["rerun"] = stage_calls("rerun") if len(rerun_files()) == 10 else \
        [(j, "v2_vs_expert", AF_PMCID, "HA") for j in JUDGE_NAMES for _ in range(10)]
    expert_chars = _chars_expert()
    for kind, calls in calls_by_stage.items():
        stage_total = 0.0
        for j in JUDGE_NAMES:
            mine = [c for c in calls if c[0] == j]
            toks, usd = [], 0.0
            for c in mine:
                chars = expert_chars if c[1] == "v2_vs_expert" else _chars(c[1], c[2], c[3])
                t = chars / cpt[j]
                toks.append(t)
                cost = spend.estimate(j, t, out_tok[j])
                per_call[f"{kind}|{'|'.join(c)}"] = cost
                usd += cost
            if mine:
                lines.append(f"| {kind} | {j} | {len(mine)} | {sum(toks) / len(toks):,.0f} | {usd:.3f} |")
            stage_total += usd
        lines.append(f"| {kind} | all | {len(calls)} | | **{stage_total:.3f}** |")
        if kind != "pilot":
            total += stage_total
    lines += ["", f"Stage 1, stage 2 and the rerun scoring together: **{total:.2f} USD** at most. The pilot calls are "
              "part of stage 1, so they are not counted twice. The rerun scoring is estimated with the final-system "
              "AlphaFold 2 output in place of the reruns when the 10 rerun files are not all present."]
    (RES / "cost_estimate_flash.md").write_text("\n".join(lines) + "\n")
    (RES / "cost_estimate_flash_calls.json").write_text(json.dumps(per_call, indent=0))
    print("\n".join(lines))


def _chars_expert() -> int:
    human, copilot = sides("v2_vs_expert", AF_PMCID)
    a = {f: common.plain(human.get(f, "")) for f in common.FIELDS}
    b = {f: common.plain(copilot.get(f, "")) for f in common.FIELDS}
    paper_part, rest_part = prompts.judge_parts(common.paper_text(AF_PMCID, "registry")[0], QUESTIONS, a, b)
    return len(prompts.JUDGE_SYSTEM) + len(paper_part) + len(rest_part)


def _est() -> dict:
    return json.loads((RES / "cost_estimate_flash_calls.json").read_text())


def _gate(name: str) -> dict:
    path = RES / f"{name}_gate.json"
    if not path.exists():
        raise SystemExit(f"refused: {path.name} missing")
    gate = json.loads(path.read_text())
    if not gate.get("passed"):
        raise SystemExit(f"refused: {name} gate did not pass")
    return gate


def _set_call_cap(kind: str) -> None:
    """Count budget: the stage's calls not already made in an earlier stage, plus failed attempts already spent
    in this stage (retries of parse failures and rate-limited calls count against the call cap)."""
    stage = f"flash_{kind}"
    other = set()
    if VERDICTS.exists():
        with VERDICTS.open() as handle:
            other = {(r["judge"], r["comparison"], r["pmcid"], r["order"]) for r in csv.DictReader(handle) if r["stage"] != stage}
    expected = sum(1 for c in stage_calls(kind) if c not in other)
    failed = 0
    if spend.LEDGER.exists():
        with spend.LEDGER.open() as handle:
            failed = sum(1 for r in csv.DictReader(handle) if r["stage"] == stage and r["status"] != "ok")
    # Calls of this stage that were made, then set aside because their input was replaced (their verdicts are
    # in archive/), so a redo of exactly those calls fits under the cap.
    current = _verdict_keys()
    superseded = 0
    if spend.LEDGER.exists():
        with spend.LEDGER.open() as handle:
            superseded = sum(1 for r in csv.DictReader(handle) if r["stage"] == stage and r["status"] == "ok"
                             and (r["judge"], r["comparison"], r["paper"], r["order"]) not in current)
    spend.STAGE_CALLS[stage] = max(1, expected + failed + superseded)


def _verdict_keys() -> set:
    keys = set()
    if VERDICTS.exists():
        with VERDICTS.open() as handle:
            for r in csv.DictReader(handle):
                keys.add((r["judge"], r["comparison"], r["pmcid"], r["order"]))
    return keys


def pilot() -> None:
    calls = stage_calls("pilot")
    print(json.dumps(run_calls("flash_pilot", calls)), flush=True)
    spend.verify(strict=True)
    est = _est()
    led = [r for r in spend.ledger() if r["stage"] == "flash_pilot"]
    verdict_keys = _verdict_keys()
    out = {"judges": {}, "parsed": sum(1 for c in calls if c in verdict_keys), "expected": len(calls)}
    ok_cost = True
    for j in JUDGE_NAMES:
        rows = [r for r in led if r["judge"] == j]
        okr = [r for r in rows if r["status"] == "ok"]
        measured = sum(float(r["cost_usd"] or 0) for r in rows)
        est_sum = sum(est[f"pilot|{'|'.join(c)}"] for c in calls if c[0] == j)
        mean_m, mean_e = measured / max(len(okr), 1), est_sum / 3
        out["judges"][j] = {"model": spend.JUDGES[j]["model"], "endpoint": spend.JUDGES[j]["endpoint"],
                            "providers": sorted({r["provider"] for r in rows if r["provider"]}),
                            "models_returned": sorted({r["model"] for r in rows if r["model"]}),
                            "attempts": len(rows), "measured_usd": round(measured, 6), "mean_measured_usd": round(mean_m, 6),
                            "mean_estimate_usd": round(mean_e, 6), "ratio": round(measured / est_sum, 3) if est_sum else None,
                            "mean_prompt_tokens": round(sum(int(r["prompt_tokens"]) for r in okr) / max(len(okr), 1)),
                            "mean_completion_tokens": round(sum(int(r["completion_tokens"]) for r in okr) / max(len(okr), 1)),
                            "mean_reasoning_tokens": round(sum(int(r["reasoning_tokens"] or 0) for r in okr) / max(len(okr), 1)),
                            "mean_latency_s": round(sum(float(r["latency_s"]) for r in okr) / max(len(okr), 1), 1)}
        if mean_m > 1.3 * mean_e:
            ok_cost = False
    out["all_parsed"] = out["parsed"] == len(calls)
    out["cost_within_1.3x"] = ok_cost
    out["passed"] = bool(out["all_parsed"] and ok_cost)
    (RES / "flash_pilot_gate.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def write_skipped() -> None:
    thirty_set = set(thirty())
    rows = [{"pmcid": p, "in_gavin_30": p in thirty_set, "reason": "final-system output is the relevance gate refusal"}
            for p in gate_rejected()]
    with (RES / "skipped_gate_rejected.tsv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pmcid", "in_gavin_30", "reason"], delimiter="\t")
        writer.writeheader()
        writer.writerows(rows)


def _ratios() -> dict:
    """Measured cost over estimate per judge, from the pilot; never below 0.5, so projections stay cautious."""
    gate = _gate("flash_pilot")
    return {j: max(gate["judges"][j]["ratio"], 0.5) for j in JUDGE_NAMES}


def stage1() -> None:
    ratio = _ratios()
    write_skipped()
    _set_call_cap("stage1")
    calls = stage_calls("stage1")
    papers = thirty()
    for start in range(0, len(papers), 10):
        chunk = set(papers[start:start + 10])
        t = spend.totals()
        print(f"chunk {start // 10 + 1}: ledger total {t['all']:.4f}, flash_stage1 {t['stage'].get('flash_stage1', 0):.4f}", flush=True)
        print(json.dumps(run_calls("flash_stage1", [c for c in calls if c[2] in chunk])), flush=True)
        spend.verify(strict=True)
    import analyse
    stats = analyse.stage1_gate()
    t = spend.totals()["stage"]
    spent = t.get("flash_stage1", 0.0) + t.get("flash_pilot", 0.0)
    est = _est()
    projected = sum(est[f"stage1|{'|'.join(c)}"] * ratio[c[0]] for c in calls)
    stats.update({"stage1_spent_usd_with_pilot": round(spent, 4), "stage1_projected_usd": round(projected, 4),
                  "cost_within_1.3x": spent <= 1.3 * projected})
    stats["passed"] = bool(stats["kappa_ok"] and stats["parse_ok"] and stats["cost_within_1.3x"])
    (RES / "flash_stage1_gate.json").write_text(json.dumps(stats, indent=1))
    print(json.dumps(stats, indent=1))


def _rerun_reserve() -> float:
    calls = stage_calls("rerun")
    if len(rerun_files()) == 10 and all(c in done_keys() for c in calls):
        return 0.0
    return max(0.0, RERUN_RESERVE - spend.totals()["stage"].get("flash_rerun", 0.0))


def stage2() -> None:
    _gate("flash_stage1")
    ratio = _ratios()
    est = _est()
    _set_call_cap("stage2")
    calls = stage_calls("stage2")
    papers = stage2_papers()
    i = 0
    while i < len(papers):
        done = done_keys()
        t = spend.totals()
        room = min(spend.GLOBAL_CAP - _rerun_reserve() - t["all"],
                   spend.STAGE_CAP["flash_stage2"] - t["stage"].get("flash_stage2", 0.0))
        chunk, need = [], 0.0
        for p in papers[i:i + 24]:
            cost = 1.3 * sum(est[f"stage2|{'|'.join(c)}"] * ratio[c[0]] for c in calls if c[2] == p and c not in done)
            if need + cost > room:
                break
            chunk.append(p)
            need += cost
        if not chunk:
            judged = sum(1 for p in papers if all(c in done for c in calls if c[2] == p))
            raise SystemExit(f"STOP: budget room {room:.2f} USD cannot fit the next paper; {judged} of {len(papers)} papers judged")
        print(f"papers {i + 1} to {i + len(chunk)}: need about {need:.3f} USD, room {room:.2f}", flush=True)
        print(json.dumps(run_calls("flash_stage2", [c for c in calls if c[2] in set(chunk)])), flush=True)
        spend.verify(strict=True)
        i += len(chunk)


def rerun() -> None:
    if len(rerun_files()) != 10:
        raise SystemExit(f"refused: {len(rerun_files())} of 10 rerun files present")
    _gate("flash_stage1")
    _set_call_cap("rerun")
    print(json.dumps(run_calls("flash_rerun", stage_calls("rerun"))), flush=True)
    spend.verify(strict=True)


def gateoff() -> None:
    """Judge the gate-off final-system drafts of the papers the relevance gate refused."""
    missing = [p for p in gate_rejected() if not (GATE_OFF_DIR / f"{p}.json").exists()]
    if missing:
        raise SystemExit(f"refused: no gate-off draft for {len(missing)} papers: {missing}")
    _gate("flash_stage1")
    _set_call_cap("gateoff")
    print(json.dumps(run_calls("flash_gateoff", stage_calls("gateoff"))), flush=True)
    spend.verify(strict=True)


def smoke() -> None:
    for j in JUDGE_NAMES:
        r = spend.call("flash_smoke", j, "Reply with one JSON object only.", "", 'Return the JSON object {"ok": true}.',
                       paper="smoke", comparison="smoke", order="-", max_tokens=600)
        print(j, r["status"], {k: r["row"].get(k) for k in ("provider", "model", "prompt_tokens", "completion_tokens",
                                                             "reasoning_tokens", "cost_usd", "cost_source", "note")}, repr(r["text"][:40]))


def main() -> None:
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    RES.mkdir(parents=True, exist_ok=True)
    commands = {"estimate": estimate, "smoke": smoke, "pilot": pilot, "stage1": stage1, "stage2": stage2, "rerun": rerun, "gateoff": gateoff}
    if command not in commands:
        raise SystemExit(__doc__)
    if command == "stage1":
        _gate("flash_pilot")
    commands[command]()
    if command != "estimate":
        spend.status()


if __name__ == "__main__":
    main()
