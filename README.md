# CSE291A Project: Memory Aware Agent Edge Serving
Team 12: Jonathan Lu

Admission and scheduling for agent workloads on a single 8 GB GPU. Phase 1 characterizes a
fixed-concurrency FIFO scheduler, Phase 2 adds memory-aware policies, ending in **Slot Reserved**
(`slot_reserve`), which admits new tasks only when the KV cache is below a certain
threshold to allow existing tasks room to grow, retains each task's KV in its reserved slot, and
gives continuing steps priority.

## Setup

- **Hardware:** Windows 10, RTX 3060 Ti (8 GB), i7-12700K
- **Runtime:** llama.cpp b11669, CUDA 13.4
- **Model:** Llama-3.1-8B-Instruct, Q4_K_M, f16 KV cache (128 KiB per token)
- **Server configuration:** `-c 20480 -np 16 --kv-unified -ngl 99 -fa on --metrics --cache-ram 0 --slot-save-path results\slot_cache`

The 20,480-token pool is one unified KV cache (2.5 GiB) shared by 16 slots. `run.py` starts and
stops the server itself (`src/inference/server.py`). `start_server.ps1` is only for manual testing.
`--slot-save-path` is required by the slot erase endpoint that the memory-aware policies use.

## Layout

```
CSE291a/
  data/
    corpus/            corpus data
    workloads/         workloads
  llama-b11669/        llama.cpp binaries
  models/              GGUF model
  results/             one folder per run, analysis output, plots/
  src/                 uv project
    inference/
      agents.py        user and task simulation
      client.py        /completion, /tokenize, slot erase
      scheduler.py     scheduling policies
      server.py        start/stop llama-server
      telemetry.py     background polling of /metrics and /slots
    analyze.py         metrics and summary tables
    arrivals.py        open-loop workloads from FIFO's measured capacity
    corpus.py          generate the corpus
    experiments.py     experiment definitions
    generate.py        define and generate workloads
    plotting.py        figures from the analysis CSVs
    run.py             run one workload
    sweep.py           run experiments
```

## Usage
The raw measurements are committed, so the analysis and figures can be by running only the last two commands.

From `src/`:

```powershell
uv sync                                     # install dependencies
uv run generate.py                          # generate workloads

# Phase 1: FIFO characterization
uv run sweep.py REF E1 E2 E3 E4             # add --dry-run to list planned runs
uv run analyze.py                           # results\runs.csv, summary.csv, per_type.csv

# Phase 2: memory-aware policies
uv run arrivals.py                          # open-loop workloads at 50-160% of FIFO's best throughput
uv run sweep.py P1 P2

uv run analyze.py
uv run plotting.py                          # results\plots\*.png
```

`arrivals.py` reads `runs.csv`, so `analyze.py` must run after Phase 1. Measured run time: REF 1.9 h, E1 5.3 h, E2 6.8 h, E3 5.2 h,
E4 3.2 h, P1 4.4 h, P2 7.0 h, about 34 h in total. An interrupted sweep resumes by skipping
runs whose folder has a `meta.json`.

## Data

Workload text is sampled from two fixed corpora in `data/corpus/`, built once by `corpus.py`:

| File | Source | Size |
|---|---|---|
| `corpus_code.txt` | All top-level modules of the Python 3.13 standard library (`*.py`), concatenated in sorted order | 4.5M characters |
| `corpus_prose.txt` | The Python 3.15 documentation in plain-text form (`.txt` files, all sections) | 15.4M characters |

`generate.py` builds every prompt, user message and tool result from contiguous chunks of
200–500 tokens (about 4 characters per token), each taken from a random offset in a randomly
chosen corpus (code or prose, 50/50). The workload files are reproducible, regenerating
them reproduces the committed files byte for byte.

## Workloads

Six task types (sizes in tokens):

| Type | Steps | Input | Output | Tool Output | Agent Final |
|---|---|---|---|---|---|
| `short_short` | 1 | 400–600 | 60–90 |||
| `short_long` | 1 | 400–600 | 300–500 |||
| `long_short` | 1 | 4,000–6,000 | 60–90 |||
| `long_long` | 1 | 4,000–6,000 | 300–500 |||
| `agent_short` | 3–5 | 200–400 | 100–160 | 200–600 | 200–400 |
| `agent_long` | 10–12 | 200–400 | 100–160 | 200–600 | 200–400 |

Agents sleep for a tool delay after each step, then append a tool result to their context.
All agents share a 1,500 token system prompt, and all one step prompts share a 100 token system prompt.
Every output is generated to its full requested length (`ignore_eos`).

Each workload file is a shuffled list of tasks, generated in three replicas
(`<name>_670.json` … `_672.json`). Two load models are used:

- **Closed loop:** 16 simulated users each repeatedly take the next task and run it to completion.
- **Open loop:** `arrivals.py` takes the first 40 tasks of each `_670` mix and gives them Poisson
arrival times at 50, 80, 100, 120 and 160% of FIFO's best zero-failure throughput from E1
(`<mix>_load<P>_670.json`). Each task starts at is queued at its arrival time.

## Policies

| Name | Code | Admission |
|---|---|---|
| FIFO | `fifo` | At most K requests at once, in arrival order |
| No Cache | `slot_discard` | A request is admitted only if its exact token count (`/tokenize` + output length) fits in the free KV pool; its slot is erased after every request |
| Greedy | `slot` | Same as No Cache, but each task keeps its context in its own slot across tool calls and is routed back to it (`id_slot`); a new request may evict an idle context |
| Reserved | `slot_reserve` | Same as Greedy, but a new task starts only while tasks in progress hold under 60% of the pool (`fill`), new tasks never evict an in-progress context, continuing steps go first, and only the oldest new task is considered |

No Cache and Greedy are ablations of Reserved: each removes one component. All three share
`SlotAware` in `scheduler.py` (`fill=None` gives Greedy, `retain=False` gives No Cache).

## Experiments

| | Question | Varies |
|---|---|---|
| REF | Isolated task latency and reference outputs | Control |
| E1 | Concurrency | FIFO `K = 1, 2, 3, 4, 8` |
| E2 | Context growth | Agent step count (2–16) |
| E3 | Idle periods between agent steps | Tool delay (0–16 s) |
| E4 | Retained contexts and reusable prefixes | Shared vs. unique system prompt |
| P1 | Memory aware policies, closed loop | Greedy, No Cache, Reserved on the three E1 mixes |
| P2 | Changing arrival rates, open loop | FIFO (best K), Greedy, Reserved at 50–160% load |

The FIFO baseline is the K with the highest E1 throughput and no failed task in any replica
(K=4 for light, K=2 for mixed and agent_heavy), chosen on replica 670.

## Output

Each run folder contains `requests.jsonl` (every request: queue/start/end times, server
timings, prompt and cached token counts, assigned slot, erased slots and evicted tasks, model
output), `tasks.csv`, `telemetry.csv` (`/metrics` and per-slot KV usage), and `meta.json`
(settings and summary). `server.log` is written but not committed.

`analyze.py` computes, per run over the steady-state window:

- completed and failed tasks, throughput, p50/p95/p99 task latency, queueing time
- a per-task latency breakdown (queue, prefill, decode, tool)
- peak active KV (tokens held by running requests), average decode batch size
- cache hit rate (share of prompt tokens not recomputed) and evictions of in-progress contexts per request
- slowdown versus REF, output agreement with REF, output length ratio (1.0 = no output shortened)
- policy overhead (the `/tokenize` call before admission)

It writes `runs.csv` (one row per run), `summary.csv` (replicas averaged, with min/max) and
`per_type.csv` (per task type). `plotting.py` turns these into `results/plots/`:

| Figure | Shows |
|---|---|
| `fig_e1.png` | FIFO throughput, p95 latency, failures and peak KV vs K |
| `fig_mechanisms.png` | Context growth (E2) and idle periods (E3) |
| `fig_closed.png` | Throughput, p50 and p95 latency per policy (closed loop) |
| `fig_breakdown.png` | Time per task by component per policy |
| `fig_memory.png` | Cache hit, evictions and peak active KV per policy |
| `fig_load.png` | p95 latency and cache hit vs arrival rate (open loop) |