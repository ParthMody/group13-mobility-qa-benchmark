"""Build Task 2 (weekday vs weekend) from real Massive-STEPS test trajectories.

This script creates exactly 385 JSONL items and represents all 15 Massive-STEPS cities.
The gold label comes from the real calendar date, while the date and day name are
hidden from the model-facing prompt.

Run from the repository root:

    pip install datasets pandas pyarrow
    python src/build_task2.py

Output:
    data/task2_items.jsonl
    data/task2_sampling_report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
from datasets import load_dataset


CITY_DATASETS: dict[str, str] = {
    "Bandung": "CRUISEResearchGroup/Massive-STEPS-Bandung",
    "Beijing": "CRUISEResearchGroup/Massive-STEPS-Beijing",
    "Istanbul": "CRUISEResearchGroup/Massive-STEPS-Istanbul",
    "Jakarta": "CRUISEResearchGroup/Massive-STEPS-Jakarta",
    "Kuwait City": "CRUISEResearchGroup/Massive-STEPS-Kuwait-City",
    "Melbourne": "CRUISEResearchGroup/Massive-STEPS-Melbourne",
    "Moscow": "CRUISEResearchGroup/Massive-STEPS-Moscow",
    "New York": "CRUISEResearchGroup/Massive-STEPS-New-York",
    "Palembang": "CRUISEResearchGroup/Massive-STEPS-Palembang",
    "Petaling Jaya": "CRUISEResearchGroup/Massive-STEPS-Petaling-Jaya",
    "Sao Paulo": "CRUISEResearchGroup/Massive-STEPS-Sao-Paulo",
    "Shanghai": "CRUISEResearchGroup/Massive-STEPS-Shanghai",
    "Sydney": "CRUISEResearchGroup/Massive-STEPS-Sydney",
    "Tangerang": "CRUISEResearchGroup/Massive-STEPS-Tangerang",
    "Tokyo": "CRUISEResearchGroup/Massive-STEPS-Tokyo",
}

# Same 385-city allocation used by the uploaded Task 4 file:
# 10 cities x 26 and 5 cities x 25 = 385.
CITY_QUOTAS: dict[str, int] = {
    "Bandung": 26,
    "Beijing": 26,
    "Istanbul": 26,
    "Jakarta": 26,
    "Kuwait City": 26,
    "Melbourne": 26,
    "Moscow": 26,
    "New York": 26,
    "Palembang": 26,
    "Petaling Jaya": 26,
    "Sao Paulo": 25,
    "Shanghai": 25,
    "Sydney": 25,
    "Tangerang": 25,
    "Tokyo": 25,
}

# For the five 25-item cities, three receive 13 weekday / 12 weekend and two
# receive 12 weekday / 13 weekend. Overall: 193 weekday, 192 weekend.
ODD_CITY_WEEKDAY_13 = {"Sao Paulo", "Shanghai", "Sydney"}

WEEKDAY_CUES = {
    "office",
    "work",
    "coworking",
    "school",
    "university",
    "college",
    "classroom",
    "academic",
    "administrative building",
    "train station",
    "metro station",
    "subway",
    "light rail",
    "bus station",
    "platform",
    "commuter",
}

WEEKEND_CUES = {
    "shopping mall",
    "department store",
    "cinema",
    "multiplex",
    "theater",
    "museum",
    "park",
    "beach",
    "bar",
    "pub",
    "nightclub",
    "dessert",
    "ice cream",
    "tourist",
    "monument",
    "stadium",
    "amusement",
}

DAY_NAMES = {
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
}


@dataclass(frozen=True)
class Candidate:
    city: str
    trail_id: str
    source_user_id: str
    source_date: str
    source_day: str
    answer: str
    rows: tuple[dict[str, str], ...]
    difficulty: str
    weekday_cues: int
    weekend_cues: int
    signal_margin: int


def slugify(value: str) -> str:
    value = value.lower().strip()
    value = re.sub(r"[^a-z0-9]+", "_", value)
    return value.strip("_")


def anonymised_user_hash(city: str, user_id: str) -> str:
    raw = f"task2:{city}:{user_id}".encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:12]


def contains_cue(category: str, cues: set[str]) -> bool:
    text = category.casefold()
    return any(cue in text for cue in cues)


def assign_difficulty(categories: Iterable[str], answer: str) -> tuple[str, int, int, int]:
    """Assign a reproducible heuristic difficulty label.

    Easy: at least two cues strongly agree with the real label.
    Medium: at least one cue agrees and the evidence is not contradictory.
    Hard: weak, mixed, or misleading behavioural evidence.

    The real date always determines the answer. These cues only describe how
    obvious the item may appear to a model.
    """
    cats = list(categories)
    weekday = sum(contains_cue(cat, WEEKDAY_CUES) for cat in cats)
    weekend = sum(contains_cue(cat, WEEKEND_CUES) for cat in cats)
    support = weekday if answer == "weekday" else weekend
    opposition = weekend if answer == "weekday" else weekday
    margin = support - opposition

    if support >= 2 and margin >= 2:
        difficulty = "easy"
    elif support >= 1 and margin >= 0:
        difficulty = "medium"
    else:
        difficulty = "hard"
    return difficulty, weekday, weekend, margin


def load_city_candidates(
    city: str,
    dataset_id: str,
    min_checkins: int,
    max_checkins: int,
    cache_dir: str | None,
) -> list[Candidate]:
    print(f"Loading {city}: {dataset_id} [tabular/test]")
    ds = load_dataset(
        dataset_id,
        "tabular",
        split="test",
        cache_dir=cache_dir,
    )

    required = ["trail_id", "user_id", "venue_category", "venue_city", "timestamp"]
    missing = [col for col in required if col not in ds.column_names]
    if missing:
        raise ValueError(f"{city}: missing required columns: {missing}")

    df = ds.select_columns(required).to_pandas()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["trail_id", "user_id", "venue_category", "timestamp"]).copy()
    df["trail_id"] = df["trail_id"].astype(str)
    df["user_id"] = df["user_id"].astype(str)
    df["venue_category"] = df["venue_category"].astype(str).str.strip()
    df = df[df["venue_category"].ne("")]
    df["source_date"] = df["timestamp"].dt.strftime("%Y-%m-%d")

    candidates: list[Candidate] = []

    # Grouping by trail + date prevents a malformed multi-day trail from leaking
    # more than one calendar day into a question.
    group_cols = ["trail_id", "user_id", "source_date"]
    for (trail_id, user_id, source_date), group in df.groupby(group_cols, sort=False):
        group = group.sort_values("timestamp", kind="stable")
        if not (min_checkins <= len(group) <= max_checkins):
            continue

        day = group.iloc[-1]["timestamp"].day_name()
        answer = "weekend" if day in {"Saturday", "Sunday"} else "weekday"

        sequence = tuple(
            {
                "poi_category": str(row.venue_category),
                "locality": str(row.venue_city) if pd.notna(row.venue_city) else city,
                "relative_time": row.timestamp.strftime("D+0 %H:%M"),
            }
            for row in group.itertuples(index=False)
        )

        difficulty, weekday_cues, weekend_cues, margin = assign_difficulty(
            (row["poi_category"] for row in sequence), answer
        )

        candidates.append(
            Candidate(
                city=city,
                trail_id=str(trail_id),
                source_user_id=str(user_id),
                source_date=str(source_date),
                source_day=day,
                answer=answer,
                rows=sequence,
                difficulty=difficulty,
                weekday_cues=weekday_cues,
                weekend_cues=weekend_cues,
                signal_margin=margin,
            )
        )

    print(
        f"  valid {min_checkins}-{max_checkins} check-in candidates: {len(candidates)} "
        f"({Counter(c.answer for c in candidates)})"
    )
    return candidates


def _ordered_pool(candidates: list[Candidate], rng: random.Random) -> list[Candidate]:
    """Return a reproducible pool with difficulty levels interleaved."""
    by_diff: dict[str, list[Candidate]] = defaultdict(list)
    for candidate in candidates:
        by_diff[candidate.difficulty].append(candidate)
    for values in by_diff.values():
        rng.shuffle(values)

    ordered: list[Candidate] = []
    difficulty_order = ["easy", "medium", "hard"]
    while any(by_diff[d] for d in difficulty_order):
        for difficulty in difficulty_order:
            if by_diff[difficulty]:
                ordered.append(by_diff[difficulty].pop())
    return ordered


def _pop_candidate(
    pool: list[Candidate],
    used_users: set[str],
) -> Candidate:
    """Prefer a new user, then fall back to another real trajectory."""
    for index, candidate in enumerate(pool):
        if candidate.source_user_id not in used_users:
            return pool.pop(index)
    return pool.pop(0)


def select_items(all_candidates: dict[str, list[Candidate]], seed: int) -> list[Candidate]:
    """Select 385 items globally while spreading them across available cities.

    Task 2 cannot use the exact 25/26-per-city allocation from Task 4 because
    some city test splits do not contain that many valid single-day trajectories
    after applying the 4-8 check-in filter. The selection therefore preserves the
    agreed global total and class balance, represents every city, and distributes
    items as evenly as the available data permit.
    """
    rng = random.Random(seed)
    target_counts = {"weekday": 193, "weekend": 192}

    pools: dict[tuple[str, str], list[Candidate]] = {}
    for city in CITY_DATASETS:
        for label in ("weekday", "weekend"):
            unique: dict[tuple[str, str], Candidate] = {}
            for candidate in all_candidates[city]:
                if candidate.answer == label:
                    unique[(candidate.trail_id, candidate.source_date)] = candidate
            pools[(city, label)] = _ordered_pool(list(unique.values()), rng)

    available_counts = {
        label: sum(len(pools[(city, label)]) for city in CITY_DATASETS)
        for label in target_counts
    }
    for label, target in target_counts.items():
        if available_counts[label] < target:
            raise ValueError(
                f"Not enough {label} candidates globally: need {target}, "
                f"found {available_counts[label]}. Try lowering --min-checkins "
                "or increasing --max-checkins."
            )

    selected: list[Candidate] = []
    city_counts: Counter[str] = Counter()
    city_label_counts: Counter[tuple[str, str]] = Counter()
    used_users_by_city: dict[str, set[str]] = defaultdict(set)

    # Alternate labels, with one extra weekday, so the global balance is exact.
    label_schedule: list[str] = []
    remaining = dict(target_counts)
    while remaining["weekday"] or remaining["weekend"]:
        for label in ("weekday", "weekend"):
            if remaining[label] > 0:
                label_schedule.append(label)
                remaining[label] -= 1

    for label in label_schedule:
        eligible = [
            city for city in CITY_DATASETS
            if pools[(city, label)]
        ]
        if not eligible:
            raise ValueError(f"Ran out of {label} candidates during selection")

        # Prefer the least represented city. The secondary keys spread each
        # label and favor cities with more remaining capacity when tied.
        city = min(
            eligible,
            key=lambda c: (
                city_counts[c],
                city_label_counts[(c, label)],
                -len(pools[(c, label)]),
                c,
            ),
        )
        candidate = _pop_candidate(pools[(city, label)], used_users_by_city[city])
        selected.append(candidate)
        city_counts[city] += 1
        city_label_counts[(city, label)] += 1
        used_users_by_city[city].add(candidate.source_user_id)

    # In the unlikely event that a very sparse city was skipped, swap in one of
    # its candidates while preserving the weekday/weekend totals.
    represented = set(city_counts)
    missing = [city for city in CITY_DATASETS if city not in represented]
    for missing_city in missing:
        replacement = None
        for label in ("weekday", "weekend"):
            if pools[(missing_city, label)]:
                replacement = _pop_candidate(
                    pools[(missing_city, label)], used_users_by_city[missing_city]
                )
                break
        if replacement is None:
            raise ValueError(f"{missing_city}: no valid candidates available")

        donor_indices = [
            index for index, item in enumerate(selected)
            if item.answer == replacement.answer and city_counts[item.city] > 1
        ]
        if not donor_indices:
            raise ValueError(f"Could not add representation for {missing_city}")
        donor_index = max(donor_indices, key=lambda i: city_counts[selected[i].city])
        donor = selected[donor_index]
        selected[donor_index] = replacement
        city_counts[donor.city] -= 1
        city_counts[replacement.city] += 1

    rng.shuffle(selected)
    print("\nSelected city counts (availability-aware):")
    for city in CITY_DATASETS:
        print(f"  {city}: {city_counts[city]}")
    return selected

def candidate_to_record(candidate: Candidate) -> dict[str, Any]:
    city_slug = slugify(candidate.city)
    trail_slug = slugify(candidate.trail_id)
    date_slug = candidate.source_date.replace("-", "")
    question_id = f"task2_{city_slug}_{trail_slug}_{date_slug}"

    sequence_text = "; ".join(
        f"{row['poi_category']} @ {row['relative_time']}" for row in candidate.rows
    )
    context_text = (
        f"City: {candidate.city}. User check-ins for one hidden calendar day: "
        f"{sequence_text}"
    )

    return {
        "question_id": question_id,
        "task": "task2_weekday_weekend",
        "city": candidate.city,
        "user_id": "ANONYMISED",
        "context_sequence": list(candidate.rows),
        "context_text": context_text,
        "target_time": "hidden_calendar_day",
        "question": "Does this real check-in day look like a weekday or a weekend?",
        "choices": ["weekday", "weekend"],
        "answer": candidate.answer,
        "rationale": (
            f"The original source date was {candidate.source_date} "
            f"({candidate.source_day}), so the verified label is {candidate.answer}. "
            "The calendar date and day name are hidden from the model-facing prompt."
        ),
        "source_dataset": "massive_steps",
        "metadata": {
            "answer_type": "closed",
            "eval_mode": "classification",
            "difficulty": candidate.difficulty,
            "difficulty_method": "behavioural_cue_alignment_v1",
            "weekday_cue_count": candidate.weekday_cues,
            "weekend_cue_count": candidate.weekend_cues,
            "difficulty_signal_margin": candidate.signal_margin,
            "source_split": "test",
            "source_trail_id": candidate.trail_id,
            "source_user_hash": anonymised_user_hash(candidate.city, candidate.source_user_id),
            "source_date": candidate.source_date,
            "source_day": candidate.source_day,
            "date_hidden_from_prompt": True,
            "day_name_hidden_from_prompt": True,
            "n_checkins": len(candidate.rows),
        },
    }


def validate_records(records: list[dict[str, Any]], target: int) -> None:
    if len(records) != target:
        raise ValueError(f"Expected {target} records, found {len(records)}")

    question_ids = [r["question_id"] for r in records]
    if len(question_ids) != len(set(question_ids)):
        raise ValueError("Duplicate question_id values detected")

    source_keys = [
        (r["city"], r["metadata"]["source_trail_id"], r["metadata"]["source_date"])
        for r in records
    ]
    if len(source_keys) != len(set(source_keys)):
        raise ValueError("Duplicate source trajectory/date values detected")

    actual_city_counts = Counter(r["city"] for r in records)
    missing_cities = [city for city in CITY_DATASETS if actual_city_counts[city] == 0]
    if missing_cities:
        raise ValueError(f"Cities missing from final sample: {missing_cities}")

    answer_counts = Counter(r["answer"] for r in records)
    if answer_counts != Counter({"weekday": 193, "weekend": 192}):
        raise ValueError(f"Answer allocation mismatch: {answer_counts}")

    for record in records:
        ctx = record["context_text"]
        source_date = record["metadata"]["source_date"]
        source_day = record["metadata"]["source_day"]
        if source_date in ctx or source_day in ctx:
            raise ValueError(f"Date/day leak in {record['question_id']}")
        if any(day in ctx for day in DAY_NAMES):
            raise ValueError(f"Day-name leak in {record['question_id']}")
        if record["answer"] not in record["choices"]:
            raise ValueError(f"Answer not in choices for {record['question_id']}")


def build_report(records: list[dict[str, Any]], seed: int) -> dict[str, Any]:
    return {
        "task": "task2_weekday_weekend",
        "seed": seed,
        "n_items": len(records),
        "source_split": "test",
        "class_counts": dict(Counter(r["answer"] for r in records)),
        "city_counts": dict(Counter(r["city"] for r in records)),
        "city_label_counts": {
            city: dict(Counter(r["answer"] for r in records if r["city"] == city))
            for city in CITY_DATASETS
        },
        "difficulty_counts": dict(Counter(r["metadata"]["difficulty"] for r in records)),
        "checkin_length_counts": dict(
            sorted(Counter(r["metadata"]["n_checkins"] for r in records).items())
        ),
        "construction": {
            "real_trajectories": True,
            "one_calendar_day_per_item": True,
            "unique_users_preferred": True,
            "repeated_users_allowed_when_city_split_is_too_small": True,
            "city_allocation": "availability-aware; all 15 cities represented",
            "duplicate_trajectory_dates_allowed": False,
            "gold_label_from_source_date": True,
            "date_hidden_from_model_prompt": True,
            "day_name_hidden_from_model_prompt": True,
        },
    }


def main() -> None:
    print("TASK2 GENERATOR VERSION: availability-aware-v2")
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="data/task2_items.jsonl")
    parser.add_argument("--report", default="data/task2_sampling_report.json")
    parser.add_argument("--target", type=int, default=385)
    parser.add_argument("--seed", type=int, default=5925)
    parser.add_argument("--min-checkins", type=int, default=4)
    parser.add_argument("--max-checkins", type=int, default=8)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    if args.target != 385:
        raise ValueError("This script is designed for target=385.")
    if args.min_checkins < 2 or args.max_checkins < args.min_checkins:
        raise ValueError("Invalid check-in length limits")

    all_candidates: dict[str, list[Candidate]] = {}
    for city, dataset_id in CITY_DATASETS.items():
        all_candidates[city] = load_city_candidates(
            city,
            dataset_id,
            min_checkins=args.min_checkins,
            max_checkins=args.max_checkins,
            cache_dir=args.cache_dir,
        )

    selected = select_items(all_candidates, seed=args.seed)
    records = [candidate_to_record(candidate) for candidate in selected]
    validate_records(records, target=args.target)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = build_report(records, seed=args.seed)
    report_path = Path(args.report)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\nWrote {len(records)} grounded Task 2 items to {out_path}")
    print(f"Wrote sampling report to {report_path}")
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()