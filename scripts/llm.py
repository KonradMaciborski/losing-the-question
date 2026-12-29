# Model calls shared by the scripts: keys from .env (never printed), HTTPS with the certifi bundle, retries, and a cost
# ledger (data/costs.jsonl, one line per call) that every call checks against a per-provider limit in USD.
# The ledger is held with a lock file (data/costs.lock) while it is read or written, so that several scripts can run
# at the same time; each process reads only the lines added since its last read.
import collections, contextlib, http.client, json, os, ssl, sys, threading, time, urllib.error, urllib.request
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path

import certifi

if os.name == "nt":
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parents[1]
LEDGER = ROOT / "data" / "costs.jsonl"
LOCK = ROOT / "data" / "costs.lock"
TLS = ssl.create_default_context(cafile=certifi.where())
_lock = threading.Lock()
_tally = {"pos": 0, "usd": collections.Counter()}  # USD by (key, purpose) in the ledger up to byte pos


@dataclass
class Model:
    name: str
    model_id: str
    url: str
    key: str                  # name of the variable in .env
    price_in: float           # USD per million tokens
    price_out: float
    api: str = "chat"         # "chat" (Chat Completions) or "responses" (OpenAI)
    max_out: int = 4000
    params: dict = field(default_factory=dict)

    def cost(self, tin, tout, on=None):
        m = 2.0 if self.name == "gemini" and (on or date.today()) >= date(2027, 1, 1) else 1.0  # Gemini price x2 from 2027
        return m * (tin * self.price_in + tout * self.price_out) / 1e6


# Purposes starting with MAIN count only against MAIN_LIMITS, the highest spending for the study by provider in USD; pilot
# calls keep counting everything spent with the key.
MAIN = "main-"
MAIN_LIMITS = {"OPENAI_API_KEY": 42.0, "GEMINI_API_KEY": 24.2, "SHERLOCK_API_KEY": 20.0}

OPENAI = "https://api.openai.com/v1/responses"
GEMINI = "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
SHERLOCK = "https://api-sherlock.cloudferro.com/openai/v1/chat/completions"
# Prices as used in the earlier studies (read 2026-12-13/14 for OpenAI and Gemini, 2026-12-20 for Sherlock); the
# last three Sherlock models were added 2026-12-23 with prices and reasoning settings from its /models that day
# (reasoning effort set explicitly to the provider's default).
MODELS = {m.name: m for m in [
    Model("gpt", "gpt-6.1-terra", OPENAI, "OPENAI_API_KEY", 1.00, 5.00, "responses", 6000,
          {"reasoning": {"effort": "medium"}}),
    Model("gpt-low", "gpt-6.1-terra", OPENAI, "OPENAI_API_KEY", 1.00, 5.00, "responses", 6000,
          {"reasoning": {"effort": "low"}}),  # judge variant tried in the main study's judge pilot
    Model("gemini", "gemini-3.8-flash", GEMINI, "GEMINI_API_KEY", 0.75, 3.75, "chat", 6000, {"reasoning_effort": "medium"}),
    Model("llama", "meta-llama/Llama-3.3-70B-Instruct", SHERLOCK, "SHERLOCK_API_KEY", 0.35, 0.65, "chat", 1000),
    Model("bielik", "speakleash/Bielik-11B-v3.2-Instruct", SHERLOCK, "SHERLOCK_API_KEY", 0.20, 0.30, "chat", 1000),
    Model("gptoss", "openai/gpt-oss-120b", SHERLOCK, "SHERLOCK_API_KEY", 0.15, 0.60, "chat", 6000,
          {"reasoning_effort": "medium"}),
    Model("gemma", "google/gemma-4-31B-it", SHERLOCK, "SHERLOCK_API_KEY", 0.25, 0.50, "chat", 6000,
          {"reasoning_effort": "high"}),
    Model("mistral", "mistralai/Mistral-Small-4-119B-2603", SHERLOCK, "SHERLOCK_API_KEY", 0.15, 0.55, "chat", 1000,
          {"reasoning_effort": "none"}),
]}


class ApiError(Exception):
    pass


class BudgetError(Exception):
    pass


def keys():
    out = {}
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        k, _, v = line.partition("=")
        if v.strip() and not k.strip().startswith("#"):
            out[k.strip()] = v.strip().strip("\"'")
    return out


@contextlib.contextmanager
def _held():
    """The ledger for this thread alone, among the threads of this process and the processes that use this module."""
    with _lock:
        LOCK.parent.mkdir(parents=True, exist_ok=True)
        with open(LOCK, "a+b") as f:
            f.seek(0)
            if os.name == "nt":
                while True:
                    try:
                        msvcrt.locking(f.fileno(), msvcrt.LK_LOCK, 1)  # gives up after 10 s, so try again
                        break
                    except OSError:
                        pass
            else:
                fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                if os.name == "nt":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    fcntl.flock(f, fcntl.LOCK_UN)


def _read_new():
    """Adds the complete lines written since the last read, by any process, to the tally (ledger held)."""
    if not LEDGER.exists():
        return
    with LEDGER.open("rb") as f:
        f.seek(_tally["pos"])
        data = f.read()
    end = data.rfind(b"\n") + 1
    for line in data[:end].decode("utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            _tally["usd"][(r["key"], r["purpose"])] += r["usd"]
    _tally["pos"] += end


def spent(key, prefix=""):
    with _held():
        _read_new()
        return sum(v for (k, p), v in _tally["usd"].items() if k == key and p.startswith(prefix))


def post(url, key, body, attempts=5):
    data = json.dumps(body).encode()
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json", "User-Agent": "research-client"}
    for a in range(attempts):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, data, headers), timeout=600, context=TLS) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code == 429 and any(s in detail for s in ("insufficient_quota", "credit_balance", "credits are depleted", "PerDay")):
                raise BudgetError(f"HTTP 429: {detail[:300]}") from None  # no credit left, or no requests left for this day
            if e.code not in (408, 409, 429, 500, 502, 503, 504) or a == attempts - 1:
                raise ApiError(f"HTTP {e.code}: {detail[:300]}") from None
        except (OSError, http.client.HTTPException, json.JSONDecodeError) as e:
            if a == attempts - 1:
                raise ApiError(repr(e)[:300]) from None
        print("retry", a + 1, url.split("/")[2], file=sys.stderr, flush=True)
        time.sleep(2 ** a * 3)


def _usage(reply):
    u = reply.get("usage") or {}
    tin = u.get("input_tokens", u.get("prompt_tokens", 0))
    tout = u.get("output_tokens", u.get("completion_tokens", 0))
    return tin, max(tout, u.get("total_tokens", 0) - tin)


def chat_body(model, system, messages, schema=None, schema_name="out"):
    """Request of the Chat Completions interface."""
    body = {"model": model.model_id, "messages": [{"role": "system", "content": system}] * bool(system) + messages,
            "max_tokens": model.max_out, **model.params}
    if schema:
        body["response_format"] = {"type": "json_schema", "json_schema": {"name": schema_name, "schema": schema}}
    return body


def chat_reply(r):
    """(text, reason of the end) of a reply of this interface."""
    ch = r["choices"][0]
    return ch["message"].get("content") or "", ch.get("finish_reason")


def book(model, purpose, tin, tout, usd):
    """Adds a call to the ledger."""
    with _held():
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        with LEDGER.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "key": model.key,
                                "model": model.model_id, "purpose": purpose, "tin": tin, "tout": tout,
                                "usd": round(usd, 6)}) + "\n")


def ask(model, secrets, system, messages, purpose, limits, schema=None, schema_name="out"):
    """messages: [{"role": "user"|"assistant", "content": str}, ...] after the system prompt, if system is not empty.
    Returns {"text", "finish", "tin", "tout", "usd"}; raises BudgetError before a call once the provider's limit is spent."""
    if spent(model.key, MAIN if purpose.startswith(MAIN) else "") >= limits[model.key]:
        raise BudgetError(f"limit of {model.key} reached ({limits[model.key]} USD)")
    key = secrets.get(model.key)
    if not key:
        raise ApiError(f"{model.key} missing in .env")
    if model.api == "responses":
        body = {"model": model.model_id, "input": messages, "store": False, "max_output_tokens": model.max_out,
                **({"instructions": system} if system else {}), **model.params}
        if schema:
            body["text"] = {"format": {"type": "json_schema", "name": schema_name, "schema": schema, "strict": False}}
        r = post(model.url, key, body)
        text = "".join(p.get("text", "") for it in r.get("output", []) if it.get("type") == "message"
                       for p in it.get("content", []))
        finish = (r.get("incomplete_details") or {}).get("reason") or r.get("status")
    else:
        r = post(model.url, key, chat_body(model, system, messages, schema, schema_name))
        text, finish = chat_reply(r)
    tin, tout = _usage(r)
    usd = model.cost(tin, tout)
    book(model, purpose, tin, tout, usd)
    return {"text": text, "finish": finish, "tin": tin, "tout": tout, "usd": usd}
