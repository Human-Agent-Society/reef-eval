"""Error bars: the numbers are checked against hand-worked values."""

import math

import pandas as pd
import pytest

from reef_eval import metrics


def test_mean_stderr_of_independent_rows():
    df = pd.DataFrame({"reward": [1.0, 2.0, 3.0, 4.0]})
    out = metrics.mean_stderr(df).iloc[0]
    assert out["mean"] == 2.5
    assert out["count"] == 4
    # sample sd of 1..4 is sqrt(5/3); over sqrt(4)
    assert out["stderr"] == pytest.approx(math.sqrt(5 / 3) / 2)


def test_repeats_on_one_task_do_not_narrow_the_error_bar():
    """Two tasks, attempted three times each, scoring the same every time:
    six rows, but only two independent facts."""
    df = pd.DataFrame({"task": ["a"] * 3 + ["b"] * 3, "reward": [0.0] * 3 + [1.0] * 3})

    naive = metrics.mean_stderr(df).iloc[0]["stderr"]
    clustered = metrics.mean_stderr(df, cluster="task").iloc[0]["stderr"]

    # sum over clusters of (sum of deviations)^2 = 1.5^2 + 1.5^2 = 4.5;
    # sqrt(2/1 * 4.5) / 6 = 0.5, the error of a mean of two tasks at 0 and 1.
    assert clustered == pytest.approx(0.5)
    assert naive < clustered


def test_one_row_per_cluster_is_the_plain_standard_error():
    df = pd.DataFrame({"task": list("abcde"), "reward": [0.1, 0.4, 0.4, 0.9, 0.2]})
    plain = metrics.mean_stderr(df).iloc[0]["stderr"]
    clustered = metrics.mean_stderr(df, cluster="task").iloc[0]["stderr"]
    assert clustered == pytest.approx(plain)


def test_mean_stderr_by_group_and_what_cannot_be_estimated():
    df = pd.DataFrame(
        {
            "model": ["m1", "m1", "m2", "m3", "m3"],
            "task": ["a", "b", "a", "a", "a"],
            "reward": [0.0, 1.0, 0.5, 0.2, 0.4],
        }
    )
    out = metrics.mean_stderr(df, by=["model"]).set_index("model")
    assert out.loc["m1", "stderr"] == pytest.approx(0.5)
    assert math.isnan(out.loc["m2", "stderr"])  # one row: nothing to estimate

    clustered = metrics.mean_stderr(df, by=["model"], cluster="task").set_index("model")
    assert math.isnan(clustered.loc["m3", "stderr"])  # two rows, one cluster
    assert clustered.loc["m3", "mean"] == pytest.approx(0.3)


def test_errored_episodes_are_left_out_and_show_in_the_count():
    df = pd.DataFrame({"reward": [1.0, None, 3.0]})
    out = metrics.mean_stderr(df).iloc[0]
    assert (out["mean"], out["count"]) == (2.0, 2)

    nothing = metrics.mean_stderr(pd.DataFrame({"reward": [None, None]})).iloc[0]
    assert nothing["count"] == 0
    assert math.isnan(nothing["mean"])


def test_a_missing_column_is_an_error_not_an_empty_answer():
    with pytest.raises(KeyError, match="task"):
        metrics.mean_stderr(pd.DataFrame({"reward": [1.0]}), cluster="task")
    with pytest.raises(KeyError, match="reward"):
        metrics.paired_difference(
            pd.DataFrame({"task": ["a"]}), pd.DataFrame({"task": ["a"], "reward": [1]})
        )


def test_paired_difference_cancels_task_difficulty():
    """Tasks range from hopeless to easy, and run a beats run b by 0.1 on
    every one. Each run's own error bar is wide; the difference is exact."""
    tasks = list("abcd")
    base = [0.0, 0.3, 0.6, 0.8]
    a = pd.DataFrame({"task": tasks, "reward": [x + 0.1 for x in base]})
    b = pd.DataFrame({"task": tasks, "reward": base})

    out = metrics.paired_difference(a, b).iloc[0]

    assert out["difference"] == pytest.approx(0.1)
    assert out["stderr"] == pytest.approx(0.0, abs=1e-12)
    assert out["n"] == 4
    assert metrics.mean_stderr(a).iloc[0]["stderr"] > 0.1


def test_paired_difference_averages_repeats_and_uses_shared_tasks_only():
    a = pd.DataFrame(
        {"task": ["x", "x", "y", "only-a"], "reward": [0.4, 0.6, 1.0, 9.0]}
    )
    b = pd.DataFrame({"task": ["x", "y", "only-b"], "reward": [0.0, 0.5, 9.0]})

    out = metrics.paired_difference(a, b).iloc[0]

    assert out["n"] == 2
    assert (out["a"], out["b"]) == (pytest.approx(0.75), pytest.approx(0.25))
    assert out["difference"] == pytest.approx(0.5)  # per task: 0.5 and 0.5
    assert out["stderr"] == pytest.approx(0.0, abs=1e-12)


def test_paired_difference_needs_something_to_compare():
    a = pd.DataFrame({"task": ["x"], "reward": [1.0]})
    b = pd.DataFrame({"task": ["y"], "reward": [1.0]})
    with pytest.raises(ValueError, match="share no"):
        metrics.paired_difference(a, b)

    one = metrics.paired_difference(a, a).iloc[0]
    assert (one["difference"], one["n"]) == (0.0, 1)
    assert math.isnan(one["stderr"])


def test_a_scored_row_without_a_cluster_is_refused():
    """Dropped from the error but kept in the mean, the bar would describe
    different rows from the number it sits on."""
    df = pd.DataFrame({"task": ["a", "b", None], "reward": [0.0, 1.0, 0.5]})
    with pytest.raises(ValueError, match="1 scored row"):
        metrics.mean_stderr(df, cluster="task")

    # An unscored row is left out of everything, so its missing label is moot.
    df = pd.DataFrame({"task": ["a", "b", None], "reward": [0.0, 1.0, None]})
    out = metrics.mean_stderr(df, cluster="task").iloc[0]
    assert (out["count"], out["stderr"]) == (2, pytest.approx(0.5))


def test_unused_categories_are_not_clusters_groups_or_tasks():
    tasks = pd.Categorical(["a", "a"], categories=["a", "b", "c"])
    df = pd.DataFrame({"task": tasks, "reward": [0.2, 0.4]})

    one_cluster = metrics.mean_stderr(df, cluster="task").iloc[0]
    assert math.isnan(one_cluster["stderr"])  # one real cluster, not three

    grouped = metrics.mean_stderr(df, by=["task"])
    assert grouped["task"].tolist() == ["a"]

    other = pd.DataFrame(
        {"task": pd.Categorical(["b"], categories=["a", "b", "c"]), "reward": [1.0]}
    )
    with pytest.raises(ValueError, match="share no"):
        metrics.paired_difference(df, other)
    same = metrics.paired_difference(df, df).iloc[0]
    assert same["n"] == 1


def test_rows_with_no_group_value_are_a_group_not_a_gap():
    df = pd.DataFrame({"model": ["m1", None, None], "reward": [1.0, 0.0, 1.0]})
    out = metrics.mean_stderr(df, by=["model"])
    assert out["count"].sum() == 3
    assert out[out["model"].isna()].iloc[0]["mean"] == 0.5


@pytest.mark.parametrize("name", ["mean", "count", "stderr"])
def test_grouping_by_a_column_named_like_a_result_is_refused(name):
    df = pd.DataFrame({name: ["x", "y"], "reward": [0.0, 1.0]})
    with pytest.raises(ValueError, match="Rename"):
        metrics.mean_stderr(df, by=[name])


def test_grouping_by_a_bare_name_says_to_use_a_list():
    df = pd.DataFrame({"model": ["m"], "reward": [1.0]})
    with pytest.raises(TypeError, match=r"by=\['model'\]"):
        metrics.mean_stderr(df, by="model")
