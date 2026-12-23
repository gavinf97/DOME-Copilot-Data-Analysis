"""The only way this study calls a model. Every call passes the money checks first.

Before every call: the STOP file, the hard stop on the ledger total, the stage cap, the judge cap and the
stage call-count cap (expected calls plus 5%). Every attempt, retries included, is one row in the
append-only ledger and counts toward every cap. Every 25 calls the true OpenRouter key usage is read back
and compared with the ledger.

Keys are read from the files named by OPENROUTER_API_KEY_FILE and DEEPSEEK_API_KEY_FILE and are never
printed, logged or written anywhere. The DeepSeek key is only used to report the account balance.

  python spend.py status     # ledger totals, OpenRouter key usage, DeepSeek balance
"""

import csv
import datetime as dt
import json
import math
import os
import sys
import threading
import time
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "results" / "judges"
LEDGER = RESULTS / "ledger.csv"
# Rows of earlier runs that were stopped and not used (5.27 USD), kept out of the repository (archive/ is git-ignored).
ARCHIVED_LEDGER = HERE.parent / "archive" / "ledger_stopped_runs.csv"
STOP = RESULTS / "STOP"
BASELINE = RESULTS / "baseline.json"
# Key files: set OPENROUTER_API_KEY_FILE and DEEPSEEK_API_KEY_FILE, or put the keys at the default paths.
OR_KEY = Path(os.environ.get("OPENROUTER_API_KEY_FILE", "~/.config/dome/openrouter-bench.key")).expanduser()  # the study key
DS_KEY = Path(os.environ.get("DEEPSEEK_API_KEY_FILE", "~/.config/dome/deepseek.key")).expanduser()
OR_URL = "https://openrouter.ai/api/v1/chat/completions"

# The hard stop counts the archived rows of the stopped earlier run too (5.27 USD).
GLOBAL_CAP = 15.00  # hard stop on the ledger total, archived rows included; 12.00, then 12.75, then 15.00 for the DeepSeek V4.1 redo, each raise approved by Gavin on 23 Dec 2026
CHARS_PER_TOKEN_RESERVE = 3.0  # conservative token count for the reservation before a call
VERIFY_EVERY = 25
VERIFY_TOLERANCE = 0.15
VERIFY_SLACK_USD = 0.02  # OpenRouter rounds usage; avoids a false stop on the first few cents

# Stage caps in USD and expected calls. The call cap is expected calls plus 5%, rounded up.
STAGE_CAP = {"flash_smoke": 0.02, "flash_pilot": 0.20, "flash_stage1": 3.00, "flash_stage2": 5.00, "flash_rerun": 1.00,
             "flash_gateoff": 1.00,
             "flash_uncut_full": 1.40, "flash_uncut_ctrl": 0.80,
             "flash_ds41_p30": 1.20,
             "flash_ds41_ho": 2.60, "flash_ds41_v2p30": 0.80, "flash_ds41_af": 0.25}  # DeepSeek V4.1 Flash low reasoning, judges/ds41_test.py
# flash_pilot: 9 expected calls plus the 3 zero-cost HTTP 400 attempts of the first pilot (GLM reasoning off).
STAGE_CALLS = {"flash_smoke": 6, "flash_pilot": 12, "flash_stage1": 336, "flash_stage2": 516, "flash_rerun": 30,
               "flash_gateoff": 84,
               "flash_uncut_full": 128, "flash_uncut_ctrl": 128,
               "flash_ds41_p30": 60,
               "flash_ds41_ho": 192, "flash_ds41_v2p30": 60, "flash_ds41_af": 10}  # 4 of the 30 in both orders and 20 held-out in one, 3 judges
# Each judge at most half of what the hard stop leaves after the earlier run: (12.00 - 5.27) / 2.
JUDGE_CAP = {"dsflash": 3.36, "luna": 3.36, "glmflash": 3.36, "ds41low": 4.00}

# Three judges from three model families, small and fast tiers, all through OpenRouter, each pinned to one
# endpoint (no fallbacks, every parameter supported). USD per token, list prices read on 2026-12-21.
JUDGES = {
    "dsflash": {"model": "deepseek/deepseek-v4-flash", "endpoint": "cohere/fp8", "quant": "fp8", "max_tokens": 4000,
                "price": {"in": 0.07e-6, "hit": 0.014e-6, "out": 0.14e-6},
                "extra": {"reasoning": {"enabled": False}, "temperature": 0}},
    # Test judge (23 Dec 2026, Gavin's choice): DeepSeek V4.1 Flash 1214 with reasoning at its lowest effort, low.
    "ds41low": {"model": "deepseek/deepseek-v4.1-flash-1214", "endpoint": "cohere/fp8", "quant": "fp8", "max_tokens": 16000,
                "price": {"in": 0.10e-6, "hit": 0.0025e-6, "out": 0.50e-6},
                "extra": {"reasoning": {"effort": "low"}, "temperature": 0}},
    "luna": {"model": "openai/gpt-5.6-luna", "endpoint": "openai", "quant": "unknown", "max_tokens": 6000,
             "price": {"in": 0.20e-6, "hit": 0.02e-6, "out": 1.20e-6},
             "extra": {"reasoning": {"effort": "minimal"}}},  # temperature is not a supported parameter
    "glmflash": {"model": "z-ai/glm-5.3-flash", "endpoint": "wafer/us", "quant": "nvfp4", "max_tokens": 16000,
                 "price": {"in": 0.042e-6, "hit": 0.041e-6, "out": 0.184e-6},
                 "extra": {"reasoning": {"effort": "minimal"}, "temperature": 0}},
}

FIELDS = ["time", "stage", "judge", "route", "provider", "model", "paper", "comparison", "order", "attempt",
          "status", "prompt_tokens", "cached_tokens", "cache_write_tokens", "completion_tokens",
          "reasoning_tokens", "cost_usd", "cost_source", "latency_s", "generation_id", "note"]

_lock = threading.Lock()
_reserved: dict[int, tuple[str, str, float]] = {}  # ticket -> (stage, judge, usd)
_inflight_calls: dict[str, int] = {}
_counter = {"calls": 0}
_HALT = threading.Event()
_tickets = iter(range(1, 10**9))


class Abort(SystemExit):
    """Raised when a money check fails. Stops every worker before its next call."""

    def __init__(self, message: str):
        _HALT.set()
        super().__init__(message)


def _key(path: Path) -> str:
    return path.read_text().strip()


def _get(url: str, key_path: Path) -> dict:
    with urlopen(Request(url, headers={"Authorization": f"Bearer {_key(key_path)}"}), timeout=30) as r:
        return json.load(r)


def openrouter_usage() -> float:
    return float(_get("https://openrouter.ai/api/v1/key", OR_KEY)["data"]["usage"])


def deepseek_balance() -> float | None:
    """The DeepSeek account balance, for the accounting of the earlier run; None without a key file."""
    try:
        infos = _get("https://api.deepseek.com/user/balance", DS_KEY)["balance_infos"]
    except (OSError, KeyError, ValueError):
        return None
    return sum(float(i["total_balance"]) for i in infos if i["currency"] == "USD")


def ledger(tracked_only: bool = False) -> list[dict]:
    """Ledger rows. The money checks also count the archived rows of runs that were stopped, when that local file
    exists, so the hard stop and the key usage check see every call made with the key."""
    rows = []
    for path in (LEDGER,) if tracked_only else (ARCHIVED_LEDGER, LEDGER):
        if path.exists():
            with path.open() as handle:
                rows += list(csv.DictReader(handle))
    return rows


def _append(row: dict) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in FIELDS})


def totals(rows: list[dict] | None = None) -> dict:
    rows = ledger() if rows is None else rows
    out = {"all": 0.0, "openrouter": 0.0, "deepseek_direct": 0.0, "stage": {}, "judge": {}, "calls": {}}
    for r in rows:
        cost = float(r["cost_usd"] or 0)
        out["all"] += cost
        out["deepseek_direct" if r["route"] == "direct" else "openrouter"] += cost
        out["stage"][r["stage"]] = out["stage"].get(r["stage"], 0.0) + cost
        out["judge"][r["judge"]] = out["judge"].get(r["judge"], 0.0) + cost
        out["calls"][r["stage"]] = out["calls"].get(r["stage"], 0) + 1
    return out


def baseline() -> dict:
    """OpenRouter usage and DeepSeek balance before the first paid call of the study."""
    if BASELINE.exists():
        return json.loads(BASELINE.read_text())
    data = {"time": _now(), "openrouter_usage": openrouter_usage(), "deepseek_balance": deepseek_balance()}
    RESULTS.mkdir(parents=True, exist_ok=True)
    BASELINE.write_text(json.dumps(data, indent=1))
    return data


def call_cap(stage: str) -> int:
    return math.ceil(STAGE_CALLS[stage] * 1.05)


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate(judge: str, prompt_tokens: float, out_tokens: float) -> float:
    """Cost of one call without cache, at list price."""
    p = JUDGES[judge]["price"]
    return prompt_tokens * p["in"] + out_tokens * p["out"]


def _reservation(judge: str, chars: int, max_tokens: int) -> float:
    """The most one call can cost: every prompt token uncached, every output token used."""
    p = JUDGES[judge]["price"]
    return chars / CHARS_PER_TOKEN_RESERVE * p["in"] + max_tokens * p["out"]


def _check_and_reserve(stage: str, judge: str, chars: int, max_tokens: int) -> tuple[int, float]:
    """Run every cap check and reserve the worst-case cost. Called with the lock held."""
    if _HALT.is_set():
        raise Abort("halted after an earlier check failed")
    if STOP.exists():
        raise Abort(f"STOP file present: {STOP}")
    if stage not in STAGE_CAP:
        raise Abort(f"unknown stage {stage}")
    t = totals()
    reserved_all = sum(v[2] for v in _reserved.values())
    reserved_stage = sum(v[2] for v in _reserved.values() if v[0] == stage)
    reserved_judge = sum(v[2] for v in _reserved.values() if v[1] == judge)
    calls = t["calls"].get(stage, 0) + _inflight_calls.get(stage, 0)
    if calls + 1 > call_cap(stage):
        raise Abort(f"call cap: stage {stage} has {calls} calls, cap {call_cap(stage)}")
    cost = _reservation(judge, chars, max_tokens)
    if t["all"] + reserved_all + cost > GLOBAL_CAP:
        raise Abort(f"hard stop: {t['all']:.4f} spent + {reserved_all:.4f} reserved + {cost:.4f} > {GLOBAL_CAP}")
    if t["stage"].get(stage, 0.0) + reserved_stage + cost > STAGE_CAP[stage]:
        raise Abort(f"stage cap: {stage} {t['stage'].get(stage, 0.0):.4f} + {reserved_stage:.4f} + {cost:.4f} > {STAGE_CAP[stage]}")
    if t["judge"].get(judge, 0.0) + reserved_judge + cost > JUDGE_CAP[judge]:
        raise Abort(f"judge cap: {judge} {t['judge'].get(judge, 0.0):.4f} + {reserved_judge:.4f} + {cost:.4f} > {JUDGE_CAP[judge]}")
    ticket = next(_tickets)
    _reserved[ticket] = (stage, judge, cost)
    _inflight_calls[stage] = _inflight_calls.get(stage, 0) + 1
    return ticket, cost


def verify(strict: bool = False) -> dict:
    """Compare the true OpenRouter usage since the baseline with the ledger. Abort past 15%."""
    base = baseline()
    true_delta = openrouter_usage() - base["openrouter_usage"]
    t = totals()
    inflight = 0.0 if strict else sum(v[2] for v in _reserved.values())
    limit = t["openrouter"] * (1 + VERIFY_TOLERANCE) + VERIFY_SLACK_USD + inflight
    report = {"time": _now(), "openrouter_true_delta": round(true_delta, 5), "openrouter_ledger": round(t["openrouter"], 5),
              "deepseek_balance": deepseek_balance(), "deepseek_direct_ledger": round(t["deepseek_direct"], 5)}
    with (RESULTS / "verify.log").open("a") as handle:
        handle.write(json.dumps(report) + "\n")
    if true_delta > limit:
        STOP.write_text(f"verify failed {report}\n")
        raise Abort(f"OpenRouter usage {true_delta:.4f} exceeds ledger {t['openrouter']:.4f} by more than 15%")
    return report


def _post(body: dict, timeout: int) -> dict:
    request = Request(OR_URL, data=json.dumps(body).encode(),
                      headers={"Authorization": f"Bearer {_key(OR_KEY)}", "Content-Type": "application/json"})
    with urlopen(request, timeout=timeout) as response:
        return json.load(response)


def _usage_row(judge: str, data: dict) -> dict:
    usage = data.get("usage") or {}
    ptd = usage.get("prompt_tokens_details") or {}
    ctd = usage.get("completion_tokens_details") or {}
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = int(ptd.get("cached_tokens") or 0)
    written = int(ptd.get("cache_write_tokens") or 0)
    if usage.get("cost") is not None:
        cost, source = float(usage["cost"]), "openrouter_usage_cost"
    else:
        p = JUDGES[judge]["price"]
        cost = (prompt - cached) * p["in"] + cached * p["hit"] + completion * p["out"]
        source = "computed_list_price"
    return {"prompt_tokens": prompt, "cached_tokens": cached, "cache_write_tokens": written,
            "completion_tokens": completion, "reasoning_tokens": int(ctd.get("reasoning_tokens") or 0),
            "cost_usd": round(cost, 7), "cost_source": source, "provider": data.get("provider", ""),
            "model": data.get("model", "")}


def call(stage: str, judge: str, system: str, paper_part: str, rest_part: str, *, paper: str = "",
         comparison: str = "", order: str = "", attempt_label: str = "1", validate=None,
         max_tokens: int | None = None, extra: dict | None = None) -> dict:
    """One model call with every check. At most 2 attempts for network errors. Returns
    {"text", "parsed", "status", "route", "row"}; parsed is validate(text) or None."""
    spec = JUDGES[judge]
    tokens = max_tokens or spec["max_tokens"]
    chars = len(system) + len(paper_part) + len(rest_part)
    with _lock:
        if not BASELINE.exists():
            baseline()  # the true usage before the first paid call, for the 25-call check
    last_error = ""
    for network_try in (1, 2):
        with _lock:
            ticket, reserved = _check_and_reserve(stage, judge, chars, tokens)
        body = {"model": spec["model"], "max_tokens": tokens,
                "messages": [{"role": "system", "content": system}, {"role": "user", "content": paper_part + rest_part}],
                "response_format": {"type": "json_object"}, **spec["extra"], **(extra or {}),
                "provider": {"order": [spec["endpoint"]], "allow_fallbacks": False, "require_parameters": True},
                "usage": {"include": True}}
        t0 = time.time()
        row = {"time": _now(), "stage": stage, "judge": judge, "route": "openrouter", "paper": paper,
               "comparison": comparison, "order": order, "attempt": f"{attempt_label}.{network_try}"}
        data, error, timed_out = None, "", False
        try:
            data = _post(body, timeout=420)
            if "error" in data:
                error = str(data["error"])[:300]
                data = None
        except HTTPError as exc:
            detail = ""
            try:
                detail = exc.read().decode("utf8", "ignore")[:600]
            except Exception:  # noqa: BLE001
                pass
            error = f"HTTP {exc.code} {detail}"
        except (URLError, TimeoutError, ConnectionError, OSError) as exc:
            error = f"network {type(exc).__name__}"
            timed_out = True
        row["latency_s"] = round(time.time() - t0, 2)
        text, parsed, status = "", None, "http_error"
        if data is not None:
            try:
                text = data["choices"][0]["message"].get("content") or ""
                finish = data["choices"][0].get("finish_reason", "")
            except (KeyError, IndexError, TypeError):
                text, finish = "", "no_choices"
            row.update(_usage_row(judge, data))
            row["generation_id"] = data.get("id", "")
            parsed = validate(text) if validate else None
            status = "ok" if (validate is None or parsed is not None) else "parse_fail"
            row["note"] = f"finish={finish}; endpoint={spec['endpoint']}; quant={spec['quant']}"
        else:
            # A failed call may still be billed (a timeout after the server did the work); book half the
            # worst case, so the ledger errs high and the 25-call check stays honest.
            row.update({"cost_usd": round(reserved / 2, 7) if timed_out else 0.0,
                        "cost_source": "estimated_after_timeout" if timed_out else "none_http_error",
                        "note": error.replace("\n", " ")[:600], "provider": "", "model": spec["model"]})
        row["status"] = status
        with _lock:
            _reserved.pop(ticket, None)
            _inflight_calls[stage] -= 1
            _append(row)
            _counter["calls"] += 1
            due = _counter["calls"] % VERIFY_EVERY == 0
        if due:
            with _lock:
                verify()
        if data is not None:
            return {"text": text, "parsed": parsed, "status": status, "route": "openrouter", "row": row}
        last_error = error
        if error.startswith("HTTP 4") and not error.startswith("HTTP 429"):
            break  # a bad request will not get better on a retry
        time.sleep(5)
    return {"text": "", "parsed": None, "status": "http_error", "route": "openrouter", "row": {"note": last_error}}


def status() -> None:
    t = totals()
    out = {"ledger_total_usd": round(t["all"], 4), "openrouter_ledger": round(t["openrouter"], 4),
           "deepseek_direct_ledger": round(t["deepseek_direct"], 4),
           "per_stage": {k: round(v, 4) for k, v in t["stage"].items()},
           "per_judge": {k: round(v, 4) for k, v in t["judge"].items()}, "calls": t["calls"],
           "openrouter_usage_now": openrouter_usage(), "deepseek_balance_now": deepseek_balance(),
           "baseline": baseline() if BASELINE.exists() else None, "stop_file": STOP.exists()}
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "status":
        status()
    else:
        print(__doc__)
