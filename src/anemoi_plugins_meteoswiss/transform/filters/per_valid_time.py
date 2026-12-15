"""PerValidTime — run a chain of filters once per valid time, in parallel.

Inputs with several time levels (e.g. a nowcaster that takes t-60 min,
t-10 min and t) pass all of them to the pre-processors in one FieldList.
Filters such as ``retrieve_observation``, ``clean_observation`` and
``nudge_toward_observation`` work on a single time: they pick one reference
time and leave the other fields unchanged. ``PerValidTime`` splits the
FieldList by valid time and runs a fresh copy of the chain on each part, so
every time is processed exactly as a single-time input would be. The parts
are independent and run in a thread pool.

Usage
-----

::

    pre_processors:
      - forward_transform_filter:
          per_valid_time:
            max_workers: 3
            filters:
              - retrieve_observation:
                  obs_path: observation/obs_raw_{valid_time:%Y%m%d%H%M}.parquet
                  ...
              - clean_observation:
                  obs_path_in: observation/obs_raw_{valid_time:%Y%m%d%H%M}.parquet
                  obs_path_out: observation/obs_{valid_time:%Y%m%d%H%M}.parquet
                  ...
              - nudge_toward_observation:
                  obs_path: observation/obs_{valid_time:%Y%m%d%H%M}.parquet
                  ...

String parameters containing ``{valid_time...}`` are formatted with the valid
time (a ``datetime``) of each chain, so that each time writes and reads its
own files. The other parameters are passed through unchanged.

Thread safety
-------------
Before the chains start, the fields of each time are copied into in-memory
fields (values and the metadata keys in ``_COPIED_KEYS``), so that the
threads never touch the underlying GRIB handles. Fields that a chain returns
unchanged are mapped back to the original fields; changed fields get their
new values on top of the original field's metadata.
"""

import logging
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any
from typing import Optional

import earthkit.data as ekd
import numpy as np
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.transform.filter import Filter

LOG = logging.getLogger(__name__)

# Metadata keys copied into the in-memory fields the chains work on: the keys
# the observation filters read, plus the usual GRIB identification keys.
_COPIED_KEYS = (
    "shortName",
    "param",
    "paramId",
    "name",
    "units",
    "levtype",
    "typeOfLevel",
    "level",
    "levelist",
    "date",
    "time",
    "step",
    "startStep",
    "endStep",
    "stepType",
    "dataDate",
    "dataTime",
    "validityDate",
    "validityTime",
    "valid_datetime",
    "base_datetime",
)

_TEMPLATE_KEY = "valid_time"


def _format_valid_time(value: Any, valid_time: datetime) -> Any:
    """Format ``{valid_time...}`` placeholders in the strings of *value*, recursively."""
    if isinstance(value, str):
        if "{" + _TEMPLATE_KEY in value:
            return value.format(**{_TEMPLATE_KEY: valid_time})
        return value
    if isinstance(value, dict):
        return {k: _format_valid_time(v, valid_time) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_format_valid_time(v, valid_time) for v in value)
    return value


def _metadata_or_none(field: ekd.Field, key: str) -> Any:
    try:
        return field.metadata(key, default=None)
    except Exception:  # some keys cannot be decoded for some fields
        return None


def _in_memory_copy(field: ekd.Field) -> ekd.Field:
    """Copy *field* into an in-memory field with its values and the metadata keys
    the filters read, so that threads do not touch the original field's GRIB handle."""
    metadata = {}
    for key in _COPIED_KEYS:
        value = _metadata_or_none(field, key)
        if value is not None:
            metadata[key] = value
    valid_time = field.datetime()["valid_time"]
    metadata["valid_datetime"] = valid_time.isoformat()
    metadata.setdefault("date", int(valid_time.strftime("%Y%m%d")))
    metadata.setdefault("time", int(valid_time.strftime("%H%M")))
    metadata.setdefault("step", 0)
    metadata.setdefault("validityDate", int(valid_time.strftime("%Y%m%d")))
    metadata.setdefault("validityTime", int(valid_time.strftime("%H%M")))
    metadata.setdefault("dataDate", metadata["date"])
    metadata.setdefault("dataTime", metadata["time"])
    metadata["values"] = np.asarray(field.to_numpy(flatten=True))
    copy = ekd.from_source("list-of-dicts", [metadata])[0]
    try:
        ok = copy.datetime()["valid_time"] == valid_time
    except Exception:  # e.g. a step spelling the in-memory field cannot parse ("2h50m")
        ok = False
    if not ok:
        # Describe the time by the valid time alone (the filters only use the valid time).
        metadata.update(date=int(valid_time.strftime("%Y%m%d")), time=int(valid_time.strftime("%H%M")), step=0)
        copy = ekd.from_source("list-of-dicts", [metadata])[0]
    return copy


def _field_key(field: ekd.Field) -> tuple:
    """Identify a field within one valid time."""
    return (
        _metadata_or_none(field, "shortName"),
        _metadata_or_none(field, "levtype"),
        _metadata_or_none(field, "level"),
    )


class PerValidTime(Filter):
    """Run a chain of filters once per valid time, in parallel.

    Parameters
    ----------
    filters : list of dict
        The chain, as a list of ``{filter_name: {parameters}}``. The filters
        run in order. A new instance of each filter is created for every valid
        time, with ``{valid_time...}`` placeholders in its string parameters
        formatted with that time.
    max_workers : int, optional
        Number of valid times processed at the same time. Defaults to one
        thread per valid time.
    """

    def __init__(self, filters: list, max_workers: Optional[int] = None):
        if not filters:
            raise ValueError("per_valid_time needs at least one filter in 'filters'")
        for spec in filters:
            if not isinstance(spec, dict) or len(spec) != 1:
                raise ValueError(f"Each entry of 'filters' must be a single {{name: parameters}} mapping, got {spec!r}")
        if max_workers is not None and max_workers < 1:
            raise ValueError(f"max_workers must be >= 1, got {max_workers!r}")
        self.filters = filters
        self.max_workers = max_workers
        # One chain per valid time, created on first use and kept, so that the
        # filters' own once-per-time state is respected on repeated calls.
        self._chains: dict[datetime, list[Filter]] = {}
        super().__init__()

    def _chain(self, valid_time: datetime) -> list[Filter]:
        # Imported here: importing anemoi.transform.filters loads every plugin entry
        # point, which must not happen while this package is being imported.
        from anemoi.transform.filters import filter_registry

        if valid_time not in self._chains:
            chain = []
            for spec in self.filters:
                name, params = next(iter(spec.items()))
                params = _format_valid_time(params or {}, valid_time)
                chain.append(filter_registry.create(name, **params))
            self._chains[valid_time] = chain
        return self._chains[valid_time]

    def forward(self, data: ekd.FieldList) -> ekd.FieldList:
        """Split *data* by valid time, run the chain on each part and merge the results."""
        originals = list(data)
        if not originals:
            return data

        valid_times = sorted({f.datetime()["valid_time"] for f in originals})
        LOG.info(
            "per_valid_time: running %d filter(s) on %d valid time(s): %s",
            len(self.filters),
            len(valid_times),
            ", ".join(t.isoformat() for t in valid_times),
        )

        # Build the chains in this thread: their constructors load static data
        # (e.g. the nudging d_eff cache) and may log a lot.
        chains = {t: self._chain(t) for t in valid_times}

        # In-memory copies, made in this thread (GRIB access stays single-threaded).
        copies_by_time: dict[datetime, list] = {t: [] for t in valid_times}
        original_by_copy: dict[int, ekd.Field] = {}
        for field in originals:
            copy = _in_memory_copy(field)
            original_by_copy[id(copy)] = field
            copies_by_time[field.datetime()["valid_time"]].append(copy)

        def run(valid_time: datetime) -> list:
            threading.current_thread().name = f"per_valid_time-{valid_time:%Y%m%d%H%M}"
            part = new_fieldlist_from_list(copies_by_time[valid_time])
            for flt in chains[valid_time]:
                part = flt.forward(part)
            return list(part)

        max_workers = self.max_workers or len(valid_times)
        with ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="per_valid_time") as pool:
            futures = {t: pool.submit(run, t) for t in valid_times}
            results = {t: futures[t].result() for t in valid_times}  # re-raises the first failure

        # Map the results back onto the original fields, keeping the input order.
        merged = {}
        for valid_time in valid_times:
            originals_here = {
                _field_key(original_by_copy[id(c)]): original_by_copy[id(c)] for c in copies_by_time[valid_time]
            }
            for out in results[valid_time]:
                if id(out) in original_by_copy:
                    original = original_by_copy[id(out)]
                    merged[id(original)] = original
                    continue
                key = _field_key(out)
                template = originals_here.get(key)
                if template is None:
                    raise ValueError(
                        f"per_valid_time: a filter returned a field {key} at {valid_time} that is not "
                        "in its input; only filters that change values in place are supported."
                    )
                merged[id(template)] = new_field_from_numpy(np.asarray(out.to_numpy(flatten=True)), template=template)

        n_changed = sum(1 for f in originals if merged.get(id(f)) is not f)
        dropped = [f for f in originals if id(f) not in merged]
        if dropped:
            raise ValueError(
                f"per_valid_time: the chain dropped {len(dropped)} field(s); only filters that "
                "change values in place are supported."
            )
        LOG.info("per_valid_time: %d/%d field(s) changed", n_changed, len(originals))
        return new_fieldlist_from_list([merged[id(f)] for f in originals])
