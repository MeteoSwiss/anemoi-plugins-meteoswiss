"""anemoi-inference input: GRIB files with accumulations turned into period sums.

ICON output (REA-L-CH1, ICON-CH1-EPS, ...) stores precipitation as the total
since the start of the run (``TOT_PREC``). Models trained on period sums (e.g.
``TOT_PREC_10M``, the precipitation of the last 10 minutes) need the
difference of two totals, ``period`` apart. The earlier total is usually not
one of the model's input times, so the difference cannot be done by a
pre-processor (pre-processors only see the input times); this input does it
when the files are read, then continues as the ``grib`` input (time
selection, pre-processors, renaming).

Usage
-----

::

    input:
      grib-deaccumulate:
        path: /path/to/files/*.grib
        accumulations:
          TOT_PREC_10M:          # name of the period sum, as the model expects it
            source: TOT_PREC     # shortName of the total since the start of the run
            period: 10m
        namer:
          rules: [...]
        pre_processors: [...]

For a valid time ``t``, the sum is ``total(t) - total(t - period)`` taken from
one run: the most recent run whose start is not after ``t - period`` and that
has the total at ``t`` (and at ``t - period``, unless that is the run start,
where the total is zero). With daily REA-L-CH1 runs starting at 00 UTC, the
sum for 00:00 therefore comes from the previous day's run (+24 h minus
+23 h 50). Negative differences are kept, as in the anemoi-datasets
``accumulate`` source the training data were built with.

The ``source`` fields themselves are removed: only the period sums go on.
"""

import logging
from datetime import datetime
from datetime import timedelta
from typing import Any

import earthkit.data as ekd
import numpy as np
from anemoi.inference.inputs import input_registry
from anemoi.inference.inputs.gribfile import GribFileInput
from anemoi.inference.types import Date
from anemoi.inference.types import State
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.utils.dates import as_timedelta
from earthkit.data.utils.dates import to_datetime

LOG = logging.getLogger(__name__)


def _matches(field: ekd.Field, source: str) -> bool:
    return source in (field.metadata("shortName", default=None), field.metadata("param", default=None))


def period_sums(
    fields: ekd.FieldList,
    *,
    target: str,
    source: str,
    period: timedelta,
    dates: list[datetime],
) -> tuple[list[ekd.Field], set[int]]:
    """Period sums of *source* at *dates*, and the ids of the *source* fields.

    Returns the new fields (named *target*) and the set of ``id()`` of every
    *source* field in *fields*, which the caller removes.
    """
    totals: dict[tuple[datetime, datetime], ekd.Field] = {}
    source_ids = set()
    for field in fields:
        if not _matches(field, source):
            continue
        source_ids.add(id(field))
        dt = field.datetime()
        totals[(dt["base_time"], dt["valid_time"])] = field

    runs = sorted({base for base, _ in totals}, reverse=True)
    result = []
    for date in dates:
        start = date - period
        for base in runs:
            if base > start or (base, date) not in totals:
                continue
            end_field = totals[(base, date)]
            if start == base:
                start_values = 0.0  # the total is zero at the run start
            elif (base, start) in totals:
                start_values = totals[(base, start)].to_numpy(flatten=True)
            else:
                continue
            values = end_field.to_numpy(flatten=True) - start_values
            result.append(
                new_field_from_numpy(
                    np.asarray(values),
                    template=end_field,
                    shortName=target,
                    param=target,
                    name=target,
                )
            )
            LOG.info(
                "%s at %s = %s(+%s) - %s(+%s) of the run started %s",
                target,
                date.isoformat(),
                source,
                date - base,
                source,
                start - base,
                base.isoformat(),
            )
            break
        else:
            available = sorted((b.isoformat(), v.isoformat()) for b, v in totals)
            raise ValueError(
                f"Cannot compute {target} at {date.isoformat()}: no run has {source} at both "
                f"{start.isoformat()} and {date.isoformat()} (run start, valid time) available: {available}"
            )
    return result, source_ids


@input_registry.register("grib-deaccumulate")
class GribDeaccumulateInput(GribFileInput):
    """GRIB file input that turns totals since the run start into period sums.

    Parameters
    ----------
    path : str
        Files to read, as for the ``grib`` input (file, directory or glob pattern).
    accumulations : dict
        ``{target: {"source": shortName, "period": "10m"}}``, one entry per period sum.
    **kwargs
        Passed to the ``grib`` input (``namer``, ``pre_processors``, ...).
    """

    trace_name = "grib file (deaccumulated)"

    def __init__(self, context: Any, metadata: Any, *, path: str, accumulations: dict, **kwargs: Any) -> None:
        super().__init__(context, metadata, path=path, **kwargs)
        if not accumulations:
            raise ValueError("grib-deaccumulate needs at least one entry in 'accumulations'")
        self.accumulations = {}
        for target, spec in accumulations.items():
            unknown = set(spec) - {"source", "period"}
            if unknown or "source" not in spec or "period" not in spec:
                raise ValueError(
                    f"accumulations[{target!r}] must have exactly 'source' and 'period', got {sorted(spec)}"
                )
            period = as_timedelta(spec["period"])
            if period <= timedelta(0):
                raise ValueError(f"accumulations[{target!r}]['period'] must be positive, got {spec['period']!r}")
            self.accumulations[target] = (spec["source"], period)

    def _deaccumulated(self, dates: list[Date]) -> ekd.FieldList:
        fields = list(self._fieldlist)
        dates = sorted(to_datetime(d) for d in dates)
        new_fields, drop = [], set()
        for target, (source, period) in self.accumulations.items():
            sums, source_ids = period_sums(fields, target=target, source=source, period=period, dates=dates)
            new_fields.extend(sums)
            drop |= source_ids
        return new_fieldlist_from_list([f for f in fields if id(f) not in drop] + new_fields)

    def create_input_state(self, *, dates: list[Date], ref_date_index: int = -1, **kwargs: Any) -> State:
        return self._create_input_state(
            self._deaccumulated(dates), dates=dates, ref_date_index=ref_date_index, **kwargs
        )

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        return self._load_forcings_state(self._deaccumulated(dates), dates=dates, current_state=current_state)
