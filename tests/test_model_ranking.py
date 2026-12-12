"""OMNI-0715: one total, deterministic order, accuracy before speed."""

from __future__ import annotations

import itertools
import json
from fractions import Fraction
from pathlib import Path

from hypothesis import given
from hypothesis import strategies as st

from omnitensor.benchmark.comparison import rank_runs
from omnitensor.model_ranking import Measurement, rank_models

COMPARISON = Path(__file__).parents[1] / "benchmarks/results/model-library/workload-comparison.json"

measurements = st.builds(
    Measurement,
    model_id=st.text("abcdef", min_size=1, max_size=3),
    correct=st.integers(0, 10),
    cases=st.just(10),
    rules_score=st.sampled_from([0.0, 0.5, 1.0]),
    seconds_per_case=st.sampled_from([1.0, 2.5, 30.0]),
    unfit=st.one_of(st.none(), st.just("did not finish")),
)
unique = st.lists(measurements, max_size=8, unique_by=lambda item: item.model_id)


@given(unique)
def test_the_order_does_not_depend_on_the_order_the_models_arrive_in(items):
    expected = rank_models(items)

    assert rank_models(reversed(items)) == expected
    for shuffled in itertools.islice(itertools.permutations(items), 5):
        assert rank_models(shuffled) == expected


@given(unique)
def test_a_faster_model_never_outranks_a_more_accurate_one(items):
    ranking = rank_models(items)
    by_id = {item.model_id: item for item in items}
    ranked = [by_id[item.model_id] for item in ranking.ranked]

    for earlier, later in itertools.combinations(ranked, 2):
        assert Fraction(earlier.correct, earlier.cases) >= Fraction(later.correct, later.cases)
    assert [item.rank for item in ranking.ranked] == list(range(1, len(ranking.ranked) + 1))


@given(unique)
def test_unfit_models_are_listed_apart_with_the_reason_and_never_ranked(items):
    ranking = rank_models(items)

    unfit = {item.model_id for item in items if item.unfit}
    assert {model for model, _ in ranking.not_fit} == unfit
    assert unfit.isdisjoint(item.model_id for item in ranking.ranked)


def test_accuracy_then_rules_then_speed_then_id():
    ranking = rank_models(
        [
            Measurement("z", 9, 10, 1.0, 1.0),
            Measurement("b", 10, 10, 0.5, 9.0),
            Measurement("c", 10, 10, 0.5, 5.0),
            Measurement("a", 10, 10, 0.5, 5.0),
            Measurement("d", 10, 10, 0.9, 99.0),
        ]
    )

    assert [item.model_id for item in ranking.ranked] == ["d", "a", "c", "b", "z"]


def test_equal_fractions_tie_on_the_exact_value_not_on_a_float():
    ranking = rank_models(
        [Measurement("slow", 1, 3, 0.0, 9.0), Measurement("fast", 2, 6, 0.0, 1.0)]
    )

    assert [item.model_id for item in ranking.ranked] == ["fast", "slow"]


def test_unmeasured_models_follow_every_measured_one_by_id():
    ranking = rank_models([Measurement("m", 0, 10, 0.0, 99.0)], ["y", "x", "m"])

    assert [(item.rank, item.model_id, item.measured) for item in ranking.ranked] == [
        (1, "m", True),
        (2, "x", False),
        (3, "y", False),
    ]
    assert ranking.ranked[1].correct is None


def test_the_comparison_on_file_is_what_this_function_makes_of_its_runs():
    document = json.loads(COMPARISON.read_text(encoding="utf-8"))
    installed = {
        workload: sorted(
            {entry["modelId"] for entry in document["ranking"][workload]}
            | {entry["modelId"] for entry in document["notFit"].get(workload, [])}
        )
        for workload in document["ranking"]
    }

    rebuilt = rank_runs(document["runs"], installed)

    for workload, entries in document["ranking"].items():
        assert [(e["rank"], e["modelId"], e["measured"]) for e in entries] == [
            (e["rank"], e["modelId"], e["measured"]) for e in rebuilt["ranking"][workload]
        ], workload
        assert [e["correct"] for e in entries] == [
            e["correct"] for e in rebuilt["ranking"][workload]
        ]
    for workload, entries in document["notFit"].items():
        assert [e["modelId"] for e in entries] == [
            e["modelId"] for e in rebuilt["notFit"][workload]
        ], workload
