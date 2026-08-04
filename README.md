# Waypoint Analytics — MobilityQA-Bench

A multi-task benchmark for evaluating LLM reasoning over human mobility and POI
check-in data, built on the [Massive-STEPS](https://arxiv.org/abs/2505.11239)
dataset. Beyond scoring models, the benchmark tests whether its own labels and
metrics measure what they claim.

**Live app:** https://waypoint-analytics.up.railway.app

DATA5925 · Group 13 · UNSW

---

## Overview

Five tasks over one shared record schema, spanning 15 cities across two time
periods (2013 and 2018). Each trajectory is represented identically across
tasks, so results are comparable across five distinct reasoning skills. Tasks
are evaluated zero-shot on Gemini 2.5 Flash as the baseline model.

The central question: **which kinds of mobility reasoning can an LLM actually
do, and how would you know if the benchmark itself is measuring the right
thing?**

---

## Tasks and results

| # | Task                | Type          | Items         | Result       | Baseline        |
|---|---------------------|---------------|---------------|--------------|-----------------|
| 1 | Next-POI category   | closed        | 400           | 0.268 acc    | 0.25 (chance)   |
| 2 | Weekday vs weekend  | closed        | 385           | 0.686 acc    | 0.50 (chance)   |
| 3 | Change detection    | hybrid        | 9 + 77 probes | see below    | 0.56 (majority) |
| 4 | Zero-shot reasoning | open (judged) | 385           | 0.68 (floor) | —               |
| 5 | Preference shift    | closed        | 385           | 0.600 acc    | 0.31 (majority) |

**Task 3 (change detection)** is the benchmark's core finding. The model matches
the rule-derived gold label on only 22% of cities but reads the underlying
distributions almost perfectly: 97% on 77 exact-match factual probes over the
same data, across three models (probe accuracy 80–100%, label flat 22–44%). The
label schema names only the theme that *rose* most, so by construction it cannot
express a decline. The probe result is judge-independent and isolates the
model's ability to read the data from its ability to reproduce the label
construction. This is a measurement limitation, not a model limitation.

---

## Repository structure

    src/
      build_items.py      Task 3 item, label, and probe construction
      eval_task.py        closed-task evaluation harness
      llm_zeroshot.py     zero-shot LLM runner
      evaluate.py         scoring (classification and open)
      baseline.py         majority / chance baselines
      scoreboard.py       results aggregation
    data/
      task1_items.jsonl ... task5_items.jsonl
      task3probe_results*.json
    app.py                Flask web app (Evaluate and Analysis views)
    templates/

---

## Reproducing

    pip install -r requirements.txt --break-system-packages

    # a closed task
    python -m src.eval_task --task task2 --model gemini-2.5-flash --sleep 2

    # Task 3 probe control
    python -m src.build_items
    python -m src.eval_task --task task3 --model gemini-2.5-flash --sleep 2

Set the API key in your environment before running. Results are frozen;
`data/*.json` holds the reported numbers.

---

## Findings

- **Small samples mislead in both directions.** Every headline number moved once
  scaled to hundreds of items: Task 1 0.60 to 0.27, Task 2 0.50 to 0.69,
  Task 4 0.58 to 0.68, Task 5 1.00 to 0.60.
- **The change-label schema is blind to declines** — it takes the maximum over
  rising themes only, so a dominant decline cannot be named.
- **The LLM judge scores correct answers low** — 37 of 385 Task 4 items scored
  0.5 or below despite naming the gold category, so open-task scores are floors.
- **Aggregate labels misrepresent sub-units** — a city's single change label
  describes only a minority of its own neighbourhoods.

---

## Data and ethics

Built on Massive-STEPS (Wongso, Xue and Salim, 2025), derived from Foursquare
check-ins. User IDs are anonymised and all reporting is aggregate. Mobility
traces carry re-identification risk even when anonymised; see the data card and
ethics section in the report.

## Citation

Wongso, W., Xue, H., and Salim, F. D. (2025). Massive-STEPS: Massive Semantic
Trajectories for Understanding POI Check-ins — Dataset and Benchmarks.
arXiv:2505.11239.
