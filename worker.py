#!/usr/bin/env python3
"""Orbexa training worker (Baseten Loops).

Claims one queued training job from the Orbexa app, fine-tunes a LoRA adapter on Baseten Loops
(SFT, then DPO when the dataset has preference pairs), samples every eval case with the tuned
checkpoint, posts each answer back for grading, then reports cost and checkpoint details.

Secrets come from the environment and are never printed:
  BASETEN_API_KEY          Baseten key with Loops access
  ORBEXA_WORKER_KEY        shared key for https://app.orbexa.ai/api/training-worker
Usage:
  worker.py once            claim and run one job (exit 0 when there is nothing queued)
  worker.py smoke           tiny synthetic run straight on Loops (no app involved)
"""
import json, logging, os, sys, time, urllib.request
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
for n in ("httpx", "httpcore"): logging.getLogger(n).setLevel(logging.WARNING)

APP = os.environ.get("ORBEXA_APP", "https://app.orbexa.ai")
DEFAULT_MODEL = "Qwen/Qwen3.6-35B-A3B"


def app(action, **body):
    req = urllib.request.Request(f"{APP}/api/training-worker", data=json.dumps({"action": action, **body}).encode(),
                                 headers={"Content-Type": "application/json", "User-Agent": "orbexa-training-worker/1.0", "X-Worker-Key": os.environ["ORBEXA_WORKER_KEY"]}, method="POST")
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode() or "{}")


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


class Meter:
    def __init__(self):
        self.train = 0; self.prefill = 0; self.sample = 0


def build_sft(tok, messages, answer, max_len):
    from baseten.loops import Datum, ModelInput, TensorData
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    p = tok.encode(prompt, add_special_tokens=False)
    a = tok.encode(answer, add_special_tokens=False) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
    full = p + a
    if not p or not a or len(full) - 1 > max_len:
        return None, 0
    tokens = full[:-1]
    targets = [-100] * (len(p) - 1) + list(a)
    weights = [0.0] * (len(p) - 1) + [1.0] * len(a)
    d = Datum(model_input=ModelInput.from_ints(tokens), loss_fn_inputs={
        "target_tokens": TensorData(data=targets, dtype="int64", shape=[len(targets)]),
        "weights": TensorData(data=weights, dtype="float32", shape=[len(weights)]),
    })
    return d, len(tokens)


def train(spec, sft_rows, pref_rows, eval_rows, on_case=None, meter=None):
    """Runs SFT (+DPO) on Loops and samples eval_rows. Returns a result dict."""
    from baseten.loops import AdamParams, ModelInput, SamplingParams, ServiceClient
    meter = meter or Meter()
    base = spec.get("base_model") or DEFAULT_MODEL
    max_len = int(spec.get("max_seq_len") or 8192)
    sc = ServiceClient()
    tc = None
    for attempt in range(3):
        try:
            tc = sc.create_lora_training_client(base_model=base, rank=int(spec.get("lora_rank") or 16), max_seq_len=max_len,
                                                scope=spec.get("scope") or "serverless", name=spec.get("run_name") or "orbexa-train")
            break
        except Exception as e:  # transient disconnects while the serverless trainer starts
            log(f"provision attempt {attempt + 1} failed: {type(e).__name__}: {e}")
            if attempt == 2: raise
            time.sleep(20)
    run_id = tc.run_id
    log(f"run {run_id} on {base}")
    out = {"run_id": run_id, "base_model": base, "sft_losses": [], "dpo_losses": [], "skipped": 0}
    try:
        tok = tc.get_tokenizer()
        data = []
        for r in sft_rows:
            d, n = build_sft(tok, r["messages"][:-1], r["messages"][-1]["content"], max_len)
            if d is None: out["skipped"] += 1; continue
            data.append((d, n))
        if not data:
            raise RuntimeError("No SFT examples fit the sequence limit")
        bs = int(spec.get("batch_size") or 4)
        lr = float(spec.get("learning_rate") or 1e-4)
        for ep in range(int(spec.get("epochs") or 2)):
            for i in range(0, len(data), bs):
                batch = data[i:i + bs]
                fb = tc.forward_backward(data=[d for d, _ in batch], loss_fn="cross_entropy").result(timeout=900.0)
                tc.optim_step(AdamParams(learning_rate=lr)).result(timeout=900.0)
                meter.train += sum(n for _, n in batch)
                loss = float(getattr(fb, "loss", None) or (getattr(fb, "metrics", {}) or {}).get("loss", 0) or 0)
                out["sft_losses"].append(round(loss, 4))
                log(f"sft epoch {ep + 1} step {i // bs + 1} loss={loss:.4f}")
        # DPO on preference pairs (beta), starting from the SFT weights as the frozen reference.
        pairs = []
        if "dpo" in (spec.get("methods") or []) and len(pref_rows) >= 2:
            from baseten.loops.helpers.datum import attach_reference_logprobs
            for r in pref_rows:
                c, nc = build_sft(tok, r["prompt"], r["chosen"], max_len)
                j, nj = build_sft(tok, r["prompt"], r["rejected"], max_len)
                if c is not None and j is not None: pairs.append((c, j, nc + nj))
            if len(pairs) >= 1:
                ref = tc.save_weights_and_get_sampling_client(name="dpo-ref")
                for i in range(0, len(pairs), 2):
                    chunk = pairs[i:i + 2]
                    datums = [x for c, j, _ in chunk for x in (c, j)]
                    datums = attach_reference_logprobs(datums, ref)
                    fb = tc.forward_backward(data=datums, loss_fn="dpo", loss_fn_config={"beta": float(spec.get("dpo_beta") or 0.1)}).result(timeout=900.0)
                    tc.optim_step(AdamParams(learning_rate=float(spec.get("dpo_learning_rate") or 1e-5))).result(timeout=900.0)
                    n = sum(t for _, _, t in chunk)
                    meter.train += n; meter.prefill += n  # reference scoring
                    loss = float(getattr(fb, "loss", None) or (getattr(fb, "metrics", {}) or {}).get("loss", 0) or 0)
                    out["dpo_losses"].append(round(loss, 4))
                    log(f"dpo step {i // 2 + 1} loss={loss:.4f}")
        out["dpo_pairs"] = len(pairs)
        saved = tc.save_weights_for_sampler(name=spec.get("checkpoint_name") or "orbexa-final").result(timeout=900.0)
        out["checkpoint_path"] = saved.path
        log(f"checkpoint {saved.path}")
        samp = tc.create_sampling_client(model_path=saved.path)
        params = SamplingParams(max_tokens=int(spec.get("max_answer_tokens") or 900), temperature=0.0)
        answers = []
        for r in eval_rows:
            prompt = tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True)
            ids = tok.encode(prompt, add_special_tokens=False)
            t0 = time.time()
            res = samp.sample(prompt=ModelInput.from_ints(ids), num_samples=1, sampling_params=params)
            res = res.result(timeout=900.0) if hasattr(res, "result") else res
            seq = res.sequences[0].tokens
            ms = int((time.time() - t0) * 1000)
            text = tok.decode(seq, skip_special_tokens=True).strip()
            if "</think>" in text: text = text.split("</think>", 1)[1].strip()
            meter.prefill += len(ids); meter.sample += len(seq)
            a = {"case_id": r.get("case_id"), "holdout": bool(r.get("holdout")), "output": text, "latency_ms": ms, "prompt_tokens": len(ids), "completion_tokens": len(seq)}
            answers.append(a)
            log(f"sampled {r.get('case_id')} {ms}ms {len(seq)} tok")
            if on_case: on_case(a)
        out["answers"] = answers
        try: samp.close()
        except Exception: pass
    finally:
        try: tc.close()
        except Exception: pass
        try:
            req = urllib.request.Request(f"https://api.baseten.co/v1/loops/runs/{run_id}/deactivate", data=b"{}", method="POST",
                                         headers={"Authorization": f"Bearer {os.environ['BASETEN_API_KEY']}", "Content-Type": "application/json"})
            urllib.request.urlopen(req, timeout=60).read()
            log("run deactivated")
        except Exception as e:  # noqa
            log(f"deactivate: {e}")
    out["tokens"] = {"train": meter.train, "prefill": meter.prefill, "sample": meter.sample}
    return out


def cost_usd(tokens, prices):
    return round(tokens["train"] / 1e6 * prices["train"] + tokens["prefill"] / 1e6 * prices["prefill"] + tokens["sample"] / 1e6 * prices["sample"], 4)


def once():
    job = app("claim").get("job")
    if not job:
        log("nothing queued"); return 0
    jid = job["id"]
    log(f"claimed {jid}")
    if (job.get("spec") or {}).get("dry_run"):
        import platform, socket
        app("finish", job_id=jid, ok=True, result={"host": os.environ.get("RENDER_SERVICE_NAME") or socket.gethostname(), "runtime": f"python {platform.python_version()}",
                                                    "baseten_key_present": bool(os.environ.get("BASETEN_API_KEY"))})
        log("dry run finished"); return 0
    meter = Meter()
    try:
        def on_case(a):
            app("case_output", job_id=jid, **a)
        res = train(job["spec"], job["sft"], job["pref"], job["evals"], on_case=on_case, meter=meter)
        res.pop("answers", None)
        res["cost_usd"] = cost_usd(res["tokens"], job["spec"]["prices_usd_per_mtok"])
        app("finish", job_id=jid, ok=True, result=res)
        log(f"done cost US${res['cost_usd']}")
    except Exception as e:
        app("finish", job_id=jid, ok=False, error=str(e)[:900], result={"tokens": vars(meter)})
        log(f"failed: {e}"); return 1
    return 0


def smoke():
    rows = [{"messages": [{"role": "system", "content": "You are a credit analyst. End with 'Decision: <label>'."},
                          {"role": "user", "content": f"Loan of ${a}k, LVR {l}%, DSCR {d}."},
                          {"role": "assistant", "content": f"LVR {l}% and DSCR {d} {'meet' if l <= 70 and d >= 1.3 else 'miss'} policy.\nDecision: {'Approve' if l <= 70 and d >= 1.3 else 'Decline'}"}]}
            for a, l, d in [(250, 60, 1.5), (400, 85, 1.1), (300, 65, 1.4), (500, 75, 1.2)]]
    evals = [{"case_id": "smoke-1", "holdout": True, "messages": rows[0]["messages"][:-1]}]
    res = train({"epochs": 1, "batch_size": 4, "methods": ["sft"], "run_name": "orbexa-smoke", "checkpoint_name": "smoke"}, rows, [], evals)
    print(json.dumps({k: v for k, v in res.items()}, indent=1)[:3000])


def loop():
    """Run once, then keep polling (Render cron runs `once`; a background worker can run `loop`)."""
    while True:
        try:
            app("heartbeat")
            rc = once()
        except Exception as e:  # keep polling through transient errors
            log(f"poll error: {type(e).__name__}: {e}"); rc = 1
        time.sleep(int(os.environ.get("POLL_SECONDS", "60")))


if __name__ == "__main__":
    cmd = sys.argv[1:] or ["once"]
    if cmd == ["smoke"]: sys.exit(smoke())
    if cmd == ["loop"]: loop()
    app("heartbeat")
    sys.exit(once())
