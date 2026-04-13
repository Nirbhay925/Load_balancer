"""
main.py
Adaptive Load Balancer v2.1 — Interactive, corrected data flow, realistic failures

Changes vs v2.0
───────────────
[1] SEMI-AUTOMATIC: pauses between every phase and asks user to confirm.
    Also asks how many training rows and test tasks at startup.

[2] CORRECTED DATA FLOW:
      csv1.csv  — rows 0..WRR_ROWS-1  → Weighted Round Robin (bootstrap)
               — rows WRR_ROWS..end   → ML training data
                 (WRR real-routing observations also appended to training set)
      csv2.csv  — ALL rows            → ML testing / simulation

[3] REALISTIC FAILURES: ~20% of ML-phase tasks trigger a deliberate CPU spike
    on the model's top-ranked server, forcing the next-best selection chain
    to visibly fire. Spike dissipates via EMA over subsequent tasks.
"""

import random
import csv
import time
import json

import pandas as pd

import generate_data
from model import train_model_from_df, get_ranked_servers

# ── TUNABLES ──────────────────────────────────────────────────────────────────
INITIAL_SERVERS   = 6
MAX_SERVERS       = 9
WRR_ROWS          = 100        # rows of csv1 used for WRR bootstrap
FAILURE_THRESHOLD = 10
CPU_FAIL_LIMIT    = 90
MEM_FAIL_LIMIT    = 88
RT_FAIL_LIMIT     = 300
SCALE_CPU_TRIGGER = 78
SCALE_COOLDOWN    = 8
SPIKE_PROBABILITY = 0.20       # ~20% chance top server gets burst-loaded

CSV1        = "csv1.csv"
CSV2        = "csv2.csv"
RESULTS_LOG = "results.csv"
STATS_FILE  = "stats.json"


# ═══════════════════════════════════════════════════════════════════════════════
#  INTERACTIVE HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def ask_int(prompt: str, default: int, lo: int = 1, hi: int = 100_000) -> int:
    while True:
        raw = input(f"\n  {prompt} [default: {default}]: ").strip()
        if raw == "":
            return default
        try:
            val = int(raw)
            if not (lo <= val <= hi):
                print(f"  ✖  Must be between {lo} and {hi}.")
                continue
            return val
        except ValueError:
            print("  ✖  Not a valid number — try again.")


def pause(step: str, detail: str = ""):
    print(f"\n{'─'*60}")
    print(f"  ✅  {step}")
    if detail:
        print(f"  ℹ   {detail}")
    input("  ► Press Enter to continue...\n")


# ═══════════════════════════════════════════════════════════════════════════════
#  SERVER MANAGEMENT
# ═══════════════════════════════════════════════════════════════════════════════

def _new_server(sid, startup=False):
    cpu = random.randint(8, 25) if startup else random.randint(4, 14)
    mem = random.randint(8, 25) if startup else random.randint(4, 14)
    return {
        "id"           : sid,
        "cpu"          : cpu,
        "memory"       : mem,
        "request_count": 0,
        "status"       : "active",
        "failure_count": 0,
        "failure_type" : None,
        "avg_rt_ms"    : 70.0,
        "task_history" : [],
        "weight"       : 1.0,
    }


def init_servers(count=INITIAL_SERVERS):
    return [_new_server(i, startup=True) for i in range(1, count + 1)]


def get_active(servers):
    return [s for s in servers if s["status"] == "active"]


def find_server(servers, sid):
    for s in servers:
        if s["id"] == sid:
            return s
    return None


def load_score(s):
    return s["cpu"] * 0.5 + s["memory"] * 0.3 + (s["avg_rt_ms"] / 4) * 0.2


def update_weight(s):
    s["weight"] = max(0.05, 1.0 - load_score(s) / 120.0)


def apply_task(server, cpu_t, mem_t, req_t):
    server["cpu"]    = min(100, int(server["cpu"]    * 0.55 + cpu_t * 0.45))
    server["memory"] = min(100, int(server["memory"] * 0.55 + mem_t * 0.45))
    server["request_count"] += req_t
    rt = max(12, int(40 + (server["cpu"] + server["memory"]) * 0.45
                        + random.gauss(0, 10)))
    server["avg_rt_ms"] = round(server["avg_rt_ms"] * 0.70 + rt * 0.30, 1)
    return rt


# ═══════════════════════════════════════════════════════════════════════════════
#  FAILURE DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

def classify_failure(s):
    hi_cpu = s["cpu"]       > CPU_FAIL_LIMIT
    hi_mem = s["memory"]    > MEM_FAIL_LIMIT
    hi_rt  = s["avg_rt_ms"] > RT_FAIL_LIMIT
    if hi_cpu and hi_mem: return "FULL_OVERLOAD"
    if hi_cpu:            return "CPU_OVERLOAD"
    if hi_mem:            return "MEMORY_PRESSURE"
    if hi_rt:             return "HIGH_LATENCY"
    return None


def check_failure(server, recovery_queue):
    ftype = classify_failure(server)
    if ftype:
        server["failure_count"] += 1
        server["failure_type"]   = ftype
    else:
        server["failure_count"] = max(0, server["failure_count"] - 1)
        if server["failure_count"] == 0:
            server["failure_type"] = None

    if server["failure_count"] >= FAILURE_THRESHOLD:
        if server["task_history"]:
            recovery_queue.extend(server["task_history"])
            print(f"     ↳ {len(server['task_history'])} tasks pushed to recovery queue")
        sid = server["id"]
        server.update(_new_server(sid, startup=False))
        print(f"\n  ⚠️  Server {sid} REPLACED [{ftype}] — reset to fresh state\n")
        return True
    return False


# ═══════════════════════════════════════════════════════════════════════════════
#  SCALING
# ═══════════════════════════════════════════════════════════════════════════════

_last_scale_tick = -SCALE_COOLDOWN


def maybe_scale_up(servers, tick):
    global _last_scale_tick
    if len(servers) >= MAX_SERVERS:
        return
    if tick - _last_scale_tick < SCALE_COOLDOWN:
        return
    active = get_active(servers)
    if not active:
        return
    avg_cpu = sum(s["cpu"] for s in active) / len(active)
    if avg_cpu > SCALE_CPU_TRIGGER:
        new_id = max(s["id"] for s in servers) + 1
        servers.append(_new_server(new_id, startup=False))
        _last_scale_tick = tick
        print(f"  🔼  Avg CPU {avg_cpu:.1f}% → Server {new_id} added "
              f"(fleet: {len(servers)}/{MAX_SERVERS})")


# ═══════════════════════════════════════════════════════════════════════════════
#  [FIX 3] REALISTIC BURST SPIKE
# ═══════════════════════════════════════════════════════════════════════════════

def maybe_spike_top_server(model, cpu, mem, req, servers):
    """
    ~20% chance: burst the model's top-ranked server to >90% CPU.
    select_server() then skips it (CPU > CPU_FAIL_LIMIT) and picks rank-1.
    Spike dissipates via EMA over subsequent tasks.
    Returns spiked server ID, or None.
    """
    if random.random() >= SPIKE_PROBABILITY:
        return None
    ranked    = get_ranked_servers(model, cpu, mem, req)
    active_ids = {s["id"] for s in get_active(servers)}
    for sid, conf in ranked[:2]:
        sid = int(sid)
        if sid in active_ids:
            server = find_server(servers, sid)
            server["cpu"] = min(100, server["cpu"] + random.randint(28, 48))
            return sid
    return None


# ═══════════════════════════════════════════════════════════════════════════════
#  [FIX 2] NEXT-BEST SELECTION (load-aware — skips overloaded servers)
# ═══════════════════════════════════════════════════════════════════════════════

def select_server(model, cpu, mem, req, servers):
    """
    Walk RF probability ranking.
    Skip servers that are: (a) inactive, or (b) CPU > CPU_FAIL_LIMIT.
    Returns (server, confidence, rank_position).
    """
    ranked     = get_ranked_servers(model, cpu, mem, req)
    active_map = {s["id"]: s for s in get_active(servers)}

    for rank, (sid, conf) in enumerate(ranked):
        sid = int(sid)
        if sid not in active_map:
            continue
        server = active_map[sid]
        if server["cpu"] > CPU_FAIL_LIMIT:
            print(f"     ⚡ Server {sid} at {server['cpu']}% CPU — "
                  f"trying rank-{rank + 1}")
            continue
        return server, float(conf), rank

    # All ranked servers full — last resort: lowest load_score
    active = get_active(servers)
    if active:
        server = min(active, key=load_score)
        return server, 0.0, len(ranked)
    return None, 0.0, -1


# ═══════════════════════════════════════════════════════════════════════════════
#  RESULTS LOGGER
# ═══════════════════════════════════════════════════════════════════════════════

class Logger:
    HEADER = ["task_id","phase","server_id","cpu","memory","requests",
              "response_ms","confidence","rank_used","failure_type"]

    def __init__(self):
        self._rows = []

    def log(self, task_id, phase, server_id, cpu, mem, req,
            rt, conf, rank, ftype):
        self._rows.append([task_id, phase, server_id, cpu, mem, req,
                            rt, round(conf, 4), rank, ftype or ""])

    def save(self, path=RESULTS_LOG):
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(self.HEADER)
            writer.writerows(self._rows)
        print(f"\n  [log] {len(self._rows)} records saved → {path}")


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 2 — WEIGHTED ROUND ROBIN  (csv1 rows 0..WRR_ROWS-1)
# ═══════════════════════════════════════════════════════════════════════════════

def phase_wrr(servers, wrr_df, logger):
    print(f"{'='*60}")
    print(f"  PHASE 2 — WEIGHTED ROUND ROBIN  ({len(wrr_df)} rows from csv1)")
    print(f"{'='*60}\n")

    observations   = []
    recovery_queue = []
    processed      = 0

    for idx in range(len(wrr_df)):
        row   = wrr_df.iloc[idx]
        cpu_t = int(row["cpu"])
        mem_t = int(row["memory"])
        req_t = int(row["requests"])

        active = get_active(servers)
        if not active:
            print(f"  Task {idx+1:>4} [WRR] → No active servers — skipping.")
            continue

        for s in active:
            update_weight(s)
        server = random.choices(active,
                                weights=[s["weight"] for s in active], k=1)[0]

        rt    = apply_task(server, cpu_t, mem_t, req_t)
        ftype = classify_failure(server)
        tag   = f"  ⚡ {ftype}" if ftype else ""

        print(f"  Task {idx+1:>4} [WRR] → Server {server['id']}  "
              f"→ {rt:>4}ms  "
              f"[cpu={server['cpu']:>3}% mem={server['memory']:>3}% "
              f"w={server['weight']:.2f}]{tag}")

        logger.log(idx+1, "WRR", server["id"],
                   cpu_t, mem_t, req_t, rt, 0.0, 0, ftype)
        server["task_history"] = (server["task_history"] + [idx])[-5:]

        # Real routing decision → training observation
        observations.append([
            cpu_t, mem_t, req_t,
            round(cpu_t / max(mem_t, 1), 3),
            round(req_t / max(cpu_t, 1), 3),
            server["id"],
        ])

        check_failure(server, recovery_queue)
        maybe_scale_up(servers, idx)
        processed += 1

    print(f"\n  WRR done — {processed} tasks routed, "
          f"{len(observations)} training observations collected.")
    return observations, recovery_queue


# ═══════════════════════════════════════════════════════════════════════════════
#  PHASE 4 — ML ROUTING  (all of csv2)
# ═══════════════════════════════════════════════════════════════════════════════

def phase_ml(model, servers, test_df, recovery_queue, logger):
    print(f"{'='*60}")
    print(f"  PHASE 4 — ML ROUTING  ({len(test_df)} tasks from csv2)")
    print(f"{'='*60}\n")

    total     = 0
    fallbacks = 0

    # Recovery queue first
    if recovery_queue:
        print(f"  Processing {len(recovery_queue)} queued recovery tasks first...\n")
        for ridx in recovery_queue:
            row   = test_df.iloc[min(ridx, len(test_df) - 1)]
            cpu_t = int(row["cpu"])
            mem_t = int(row["memory"])
            req_t = int(row["requests"])
            spiked = maybe_spike_top_server(model, cpu_t, mem_t, req_t, servers)
            server, conf, rank = select_server(model, cpu_t, mem_t, req_t, servers)
            if server is None:
                print(f"  REC-{ridx+1} → No servers — skipping.")
                continue
            rt    = apply_task(server, cpu_t, mem_t, req_t)
            ftype = classify_failure(server)
            stag  = f"  [spike on srv-{spiked}]" if spiked else ""
            print(f"  REC-{ridx+1:<4} [RECV] → Server {server['id']}  "
                  f"conf={conf:.2f}  rank={rank}  → {rt}ms{stag}")
            logger.log(f"REC-{ridx+1}", "RECOVERY", server["id"],
                       cpu_t, mem_t, req_t, rt, conf, rank, ftype)
            check_failure(server, [])
            total += 1
            if rank > 0:
                fallbacks += 1
        print()

    # Main ML loop
    for idx in range(len(test_df)):
        row   = test_df.iloc[idx]
        cpu_t = int(row["cpu"])
        mem_t = int(row["memory"])
        req_t = int(row["requests"])

        # [FIX 3] Possibly spike top server before routing
        spiked = maybe_spike_top_server(model, cpu_t, mem_t, req_t, servers)

        server, conf, rank = select_server(model, cpu_t, mem_t, req_t, servers)

        if server is None:
            print(f"  Task {idx+1:>4} [ML]  → No active servers — skipping.")
            continue

        rt    = apply_task(server, cpu_t, mem_t, req_t)
        ftype = classify_failure(server)

        stag  = f"  [spike→srv-{spiked} full, used rank-{rank}]" if spiked and rank > 0 else ""
        rtag  = f"  ★ rank-{rank}" if rank > 0 and not spiked else ""
        ftag  = f"  ⚡ {ftype}" if ftype else ""

        print(f"  Task {idx+1:>4} [ML]  → Server {server['id']}  "
              f"conf={conf:.2f}  → {rt:>4}ms  "
              f"[cpu={server['cpu']:>3}% mem={server['memory']:>3}%]"
              f"{stag}{rtag}{ftag}")

        logger.log(idx+1, "ML", server["id"],
                   cpu_t, mem_t, req_t, rt, conf, rank, ftype)
        server["task_history"] = (server["task_history"] + [idx])[-5:]

        check_failure(server, recovery_queue)
        maybe_scale_up(servers, idx)

        total += 1
        if rank > 0:
            fallbacks += 1

    pct = 100 * fallbacks // max(total, 1)
    print(f"\n  ML done — {total} tasks.  "
          f"Next-best fallbacks: {fallbacks} ({pct}% of tasks).")
    return total, fallbacks


# ═══════════════════════════════════════════════════════════════════════════════
#  FINAL REPORT
# ═══════════════════════════════════════════════════════════════════════════════

def final_report(servers, wrr_count, ml_count, fallbacks, accuracy, t0):
    elapsed = round(time.time() - t0, 2)
    print(f"\n{'='*60}")
    print(f"  FINAL SYSTEM REPORT")
    print(f"{'='*60}")
    print(f"  RF Model Accuracy   : {accuracy * 100:.2f}%")
    print(f"  Tasks via WRR       : {wrr_count}")
    print(f"  Tasks via ML        : {ml_count}")
    print(f"  Total tasks         : {wrr_count + ml_count}")
    print(f"  Next-best fallbacks : {fallbacks}")
    print(f"  Fleet size          : {len(servers)} / {MAX_SERVERS}")
    print(f"  Runtime             : {elapsed}s")
    print()
    print(f"  {'ID':<4} {'CPU':>5} {'MEM':>5} {'REQS':>7} "
          f"{'AVG RT':>8}  {'STATUS':<8} {'FAILS':>5}")
    print(f"  {'──':<4} {'───':>5} {'───':>5} {'─────':>7} "
          f"{'──────':>8}  {'──────':<8} {'─────':>5}")
    for s in servers:
        print(f"  {s['id']:<4} {s['cpu']:>4}%  {s['memory']:>4}%  "
              f"{s['request_count']:>6}  {s['avg_rt_ms']:>7.1f}ms  "
              f"{s['status']:<8} {s['failure_count']:>5}")
    print(f"{'='*60}")

    stats = {
        "accuracy_pct" : round(accuracy * 100, 2),
        "tasks_wrr"    : wrr_count,
        "tasks_ml"     : ml_count,
        "total_tasks"  : wrr_count + ml_count,
        "ml_fallbacks" : fallbacks,
        "runtime_sec"  : elapsed,
        "fleet_size"   : len(servers),
        "servers"      : [{"id": s["id"], "cpu": s["cpu"], "memory": s["memory"],
                            "requests": s["request_count"], "avg_rt_ms": s["avg_rt_ms"],
                            "status": s["status"]} for s in servers],
    }
    with open(STATS_FILE, "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\n  Summary saved → {STATS_FILE}")


# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN — INTERACTIVE PIPELINE
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    t0 = time.time()

    print("\n" + "="*60)
    print("  ADAPTIVE LOAD BALANCER  v2.1")
    print("  Random Forest + DAA  |  Interactive Mode")
    print("="*60)

    # [FIX 1] Ask user for sizes
    print(f"\n  SETUP — Configure your run")
    print(f"  csv1: first {WRR_ROWS} rows → WRR bootstrap, rest → ML training")
    print(f"  csv2: all rows → ML testing\n")

    num_train = ask_int(
        f"Training rows for csv1? (min {WRR_ROWS + 50})",
        default=350, lo=WRR_ROWS + 50, hi=100_000
    )
    num_test = ask_int(
        "Test tasks for csv2?",
        default=70, lo=10, hi=50_000
    )

    # STEP 1 — Generate data
    pause("STEP 1 — Generate data",
          f"csv1={num_train} rows, csv2={num_test} tasks")

    print(f"  {'─'*58}")
    print(f"  PHASE 1 — DATA GENERATION")
    print(f"  {'─'*58}\n")
    generate_data.generate_files(num_train, num_test)

    # [FIX 2] Correct split: csv1 → WRR + training | csv2 → testing
    csv1_df  = pd.read_csv(CSV1)
    wrr_df   = csv1_df.iloc[:WRR_ROWS].reset_index(drop=True)
    train_df = csv1_df.iloc[WRR_ROWS:].reset_index(drop=True)
    test_df  = pd.read_csv(CSV2)

    print(f"\n  csv1 split → WRR: {len(wrr_df)} rows  |  "
          f"training: {len(train_df)} rows")
    print(f"  csv2       → ML testing: {len(test_df)} tasks")

    servers = init_servers(INITIAL_SERVERS)
    print(f"  {len(servers)} servers initialised.")
    logger  = Logger()

    # STEP 2 — Weighted Round Robin
    pause("STEP 2 — Weighted Round Robin",
          f"Routes csv1[0:{WRR_ROWS}] — real routing decisions appended to training.")

    wrr_obs, recovery_queue = phase_wrr(servers, wrr_df, logger)

    # Merge WRR observations into training DataFrame
    if wrr_obs:
        obs_df = pd.DataFrame(wrr_obs,
                              columns=["cpu","memory","requests",
                                       "cpu_mem_ratio","requests_per_cpu",
                                       "best_server"])
        train_df = pd.concat([train_df, obs_df], ignore_index=True)
        print(f"\n  Training set: {len(train_df)} rows "
              f"(+{len(obs_df)} WRR observations).")

    # STEP 3 — Train Random Forest
    pause("STEP 3 — Train Random Forest",
          f"Trains on {len(train_df)} rows (csv1[{WRR_ROWS}:] + WRR observations).")

    print(f"  {'─'*58}")
    print(f"  PHASE 3 — RANDOM FOREST TRAINING")
    print(f"  {'─'*58}")
    model, accuracy = train_model_from_df(train_df)

    # STEP 4 — ML routing
    pause("STEP 4 — ML routing",
          f"Routes all {len(test_df)} csv2 tasks. "
          f"~{int(SPIKE_PROBABILITY*100)}% will get next-best fallback demo.")

    ml_done, fallbacks = phase_ml(
        model, servers, test_df, recovery_queue, logger
    )

    # STEP 5 — Report
    logger.save()
    pause("STEP 5 — Final report", "")
    final_report(servers, len(wrr_df), ml_done, fallbacks, accuracy, t0)
    print("\n  Done. Output: results.csv  stats.json\n")


if __name__ == "__main__":
    main()
