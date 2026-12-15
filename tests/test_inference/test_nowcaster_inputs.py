"""Tests for the grib-deaccumulate and with-pre-processors inputs."""

from datetime import datetime
from datetime import timedelta
from types import SimpleNamespace

import earthkit.data as ekd
import numpy as np
import pytest

from anemoi_plugins_meteoswiss.inference.grib_deaccumulate import period_sums
from anemoi_plugins_meteoswiss.inference.with_pre_processors import fieldlist_to_state
from anemoi_plugins_meteoswiss.inference.with_pre_processors import state_to_fieldlist

TEN_MIN = timedelta(minutes=10)


def _totals(runs: dict) -> ekd.FieldList:
    """TOT_PREC totals since the run start: {run_start: {valid_time: value}}, plus one T_2M field."""
    records = []
    for base, values in runs.items():
        for valid, value in values.items():
            records.append(
                dict(
                    shortName="TOT_PREC",
                    param="TOT_PREC",
                    base_datetime=base.isoformat(),
                    valid_datetime=valid.isoformat(),
                    values=np.full(3, float(value)),
                )
            )
    records.append(
        dict(
            shortName="T_2M",
            param="T_2M",
            base_datetime="2024-01-01T00:00:00",
            valid_datetime="2024-01-01T03:00:00",
            values=np.full(3, 280.0),
        )
    )
    return ekd.from_source("list-of-dicts", records)


def _sums(fields, dates):
    return period_sums(list(fields), target="TOT_PREC_10M", source="TOT_PREC", period=TEN_MIN, dates=dates)


def test_period_sums_within_one_run():
    day = datetime(2024, 1, 1)
    fields = _totals(
        {day: {day + timedelta(minutes=m): v for m, v in [(110, 4.0), (120, 4.3), (170, 6.9), (180, 7.2)]}}
    )
    sums, drop = _sums(fields, [day + timedelta(minutes=120), day + timedelta(minutes=180)])
    assert [s.metadata("shortName") for s in sums] == ["TOT_PREC_10M", "TOT_PREC_10M"]
    np.testing.assert_allclose(sums[0].to_numpy(flatten=True), 0.3)
    np.testing.assert_allclose(sums[1].to_numpy(flatten=True), 0.3)
    assert sums[1].datetime()["valid_time"] == day + timedelta(minutes=180)
    assert len(drop) == 4  # every TOT_PREC field, not T_2M


def test_period_sums_at_run_start_plus_ten_minutes_uses_zero():
    day = datetime(2024, 1, 2)
    fields = _totals({day: {day + TEN_MIN: 0.25}})
    sums, _ = _sums(fields, [day + TEN_MIN])
    np.testing.assert_allclose(sums[0].to_numpy(flatten=True), 0.25)


def test_period_sums_at_midnight_use_previous_days_run():
    """For 00:00, the sum comes from the previous day's run (+24 h minus +23 h 50),
    not from the new run (which starts at 00:00 with a zero total)."""
    prev, day = datetime(2024, 1, 1), datetime(2024, 1, 2)
    fields = _totals(
        {
            prev: {day - TEN_MIN: 10.0, day: 10.4},
            day: {day: 0.0, day + TEN_MIN: 0.2},
        }
    )
    sums, _ = _sums(fields, [day, day + TEN_MIN])
    values = [float(s.to_numpy(flatten=True)[0]) for s in sums]
    np.testing.assert_allclose(values[0], 0.4)
    np.testing.assert_allclose(values[1], 0.2)


def test_period_sums_prefers_most_recent_run():
    early, late = datetime(2024, 1, 1, 0), datetime(2024, 1, 1, 3)
    t = datetime(2024, 1, 1, 4)
    fields = _totals({early: {t - TEN_MIN: 5.0, t: 5.5}, late: {t - TEN_MIN: 1.0, t: 1.2}})
    sums, _ = _sums(fields, [t])
    np.testing.assert_allclose(sums[0].to_numpy(flatten=True), 0.2)


def test_period_sums_missing_total_raises():
    day = datetime(2024, 1, 1)
    fields = _totals({day: {day + timedelta(minutes=180): 7.2}})
    with pytest.raises(ValueError, match="Cannot compute TOT_PREC_10M"):
        _sums(fields, [day + timedelta(minutes=180)])


def test_period_sums_keeps_negative_differences():
    day = datetime(2024, 1, 1)
    fields = _totals({day: {day + timedelta(minutes=50): 2.0, day + timedelta(minutes=60): 1.999}})
    sums, _ = _sums(fields, [day + timedelta(minutes=60)])
    assert float(sums[0].to_numpy(flatten=True)[0]) < 0


def test_state_fieldlist_round_trip():
    dates = [datetime(2024, 1, 1, 2), datetime(2024, 1, 1, 2, 50), datetime(2024, 1, 1, 3)]
    state = {
        "date": dates[-1],
        "fields": {
            "T_2M": np.arange(12, dtype=np.float32).reshape(3, 4),
            "PS": np.full((3, 4), 95000.0, dtype=np.float32),
        },
        "_input": "inner",
    }
    fields = state_to_fieldlist(state, dates)
    assert len(fields) == 6
    f = fields.sel(shortName="T_2M", valid_datetime=dates[1].isoformat())[0]
    np.testing.assert_array_equal(f.to_numpy(flatten=True), [4, 5, 6, 7])
    assert f.metadata("validityTime") == 250 and f.metadata("dataDate") == 20240101

    # A pre-processor replaces T_2M at 02:50 only.
    from anemoi.transform.fields import new_field_from_numpy
    from anemoi.transform.fields import new_fieldlist_from_list

    changed = [new_field_from_numpy(x.to_numpy(flatten=True) + 100, template=x) if x is f else x for x in fields]
    new_state = fieldlist_to_state(new_fieldlist_from_list(changed), state, dates)
    np.testing.assert_array_equal(new_state["fields"]["T_2M"][1], [104, 105, 106, 107])
    np.testing.assert_array_equal(new_state["fields"]["T_2M"][[0, 2]], state["fields"]["T_2M"][[0, 2]])
    np.testing.assert_array_equal(new_state["fields"]["PS"], state["fields"]["PS"])
    assert new_state["fields"]["T_2M"].dtype == np.float32
    assert state["fields"]["T_2M"][1, 0] == 4  # the original state is not modified
    assert new_state["_input"] == "inner"


def test_with_pre_processors_input_runs_pre_processors_on_inner_state():
    """The wrapper builds the inner input, runs its pre-processors on the
    per-time fields and writes the result back."""
    from unittest.mock import patch

    from anemoi_plugins_meteoswiss.inference.with_pre_processors import WithPreProcessorsInput

    dates = [datetime(2024, 1, 1, 2), datetime(2024, 1, 1, 3)]
    inner_state = {"date": dates[-1], "fields": {"T_2M": np.zeros((2, 3), dtype=np.float32)}}

    class _Inner:
        def create_input_state(self, *, dates, **kwargs):
            return inner_state

    class _AddOneAt3:
        def process(self, state):
            from anemoi.transform.fields import new_field_from_numpy
            from anemoi.transform.fields import new_fieldlist_from_list

            out = [
                new_field_from_numpy(f.to_numpy(flatten=True) + 1, template=f)
                if f.datetime()["valid_time"] == dates[1]
                else f
                for f in state["fields"]
            ]
            return {**state, "fields": new_fieldlist_from_list(out)}

    context = SimpleNamespace(reference_date=dates[-1], pre_processors={})
    metadata = SimpleNamespace(dataset_name="data")
    with patch("anemoi_plugins_meteoswiss.inference.with_pre_processors.create_input", return_value=_Inner()) as create:
        inp = WithPreProcessorsInput(context, metadata, input={"test": {}}, variables=["T_2M"])
    assert create.call_args.args[1] == {"test": {}}
    inp.__dict__["pre_processors"] = [_AddOneAt3()]  # bypass the processor registry
    state = inp.create_input_state(dates=dates)
    np.testing.assert_array_equal(state["fields"]["T_2M"], [[0, 0, 0], [1, 1, 1]])
    assert state["_input"] is inp
