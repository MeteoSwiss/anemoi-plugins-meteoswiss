"""anemoi-inference input: run pre-processors on the state of any other input.

Inputs that read from an anemoi dataset (``dataset``, ``test``, ...) do not run
pre-processors: they log a warning and pass the data through. This input
wraps such an input, turns its state into one in-memory field per variable and
time, runs the pre-processors on those fields, and writes the results back.

Usage
-----

::

    input:
      with-pre-processors:
        input:
          test:
            use_original_paths: true
        pre_processors:
          - forward_transform_filter:
              per_valid_time:
                filters: [...]

    # The constant forcings would otherwise come from this input too:
    constant_forcings:
      test:
        use_original_paths: true

Each field carries ``shortName``, ``param`` and ``name`` (the variable name),
its valid time (``valid_datetime``, ``date``/``time``, ``validityDate``/
``validityTime``, ``dataDate``/``dataTime``) and ``levtype: sfc``, which is what
the station filters (``retrieve_observation``, ``clean_observation``,
``nudge_toward_observation``) read.
"""

import logging
from typing import Any

import earthkit.data as ekd
import numpy as np
from anemoi.inference.input import Input
from anemoi.inference.inputs import create_input
from anemoi.inference.inputs import input_registry
from anemoi.inference.inputs.cutout import BlockedContext
from anemoi.inference.types import Date
from anemoi.inference.types import State
from earthkit.data.utils.dates import to_datetime

LOG = logging.getLogger(__name__)


def state_to_fieldlist(state: State, dates: list[Date], variables: list[str] | None = None) -> ekd.FieldList:
    """One in-memory field per (variable, date) of *state*; rows of each array follow *dates*."""
    records = []
    for name, values in state["fields"].items():
        if variables is not None and name not in variables:
            continue
        values = np.asarray(values)
        if values.ndim == 1:
            values = values[np.newaxis, :]
        if values.shape[0] != len(dates):
            raise ValueError(f"Field {name!r} has {values.shape[0]} time(s), expected {len(dates)} ({dates})")
        for row, date in zip(values, dates):
            date = to_datetime(date)
            ymd, hm = int(date.strftime("%Y%m%d")), int(date.strftime("%H%M"))
            records.append(
                dict(
                    shortName=name,
                    param=name,
                    name=name,
                    levtype="sfc",
                    valid_datetime=date.isoformat(),
                    date=ymd,
                    time=hm,
                    step=0,
                    validityDate=ymd,
                    validityTime=hm,
                    dataDate=ymd,
                    dataTime=hm,
                    values=row,
                )
            )
    return ekd.from_source("list-of-dicts", records) if records else ekd.from_source("empty")


def fieldlist_to_state(fields: ekd.FieldList, state: State, dates: list[Date]) -> State:
    """Write the values of *fields* back into a copy of *state* (by variable name and valid time)."""
    row_of = {to_datetime(d): i for i, d in enumerate(dates)}
    new_fields = {name: np.array(values, copy=True) for name, values in state["fields"].items()}
    for field in fields:
        name = field.metadata("shortName")
        if name not in new_fields:
            raise ValueError(f"A pre-processor returned a field {name!r} that is not in the input state")
        valid_time = field.datetime()["valid_time"]
        if valid_time not in row_of:
            raise ValueError(f"A pre-processor returned {name!r} at {valid_time}, not one of the input dates")
        target = new_fields[name]
        values = np.asarray(field.to_numpy(flatten=True), dtype=target.dtype)
        if target.ndim == 1:
            target[:] = values
        else:
            target[row_of[valid_time]] = values
    state = dict(state)
    state["fields"] = new_fields
    return state


@input_registry.register("with-pre-processors")
class WithPreProcessorsInput(Input):
    """Wrap another input and run pre-processors on its state.

    Parameters
    ----------
    input : dict or str
        Configuration of the wrapped input, e.g. ``{"test": {"use_original_paths": True}}``.
    pre_processors : list, optional
        Pre-processors applied to the wrapped input's state, as for any input.
        Pre-processors configured at the top level of the run config are
        applied too, as by other inputs.
    """

    trace_name = "with pre-processors"

    def __init__(
        self,
        context: Any,
        metadata: Any,
        *,
        input: dict | str,
        variables: list[str] | None = None,
        pre_processors: list | None = None,
        purpose: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(context, metadata, variables=variables, pre_processors=pre_processors, purpose=purpose)
        # The wrapped input must not see the run's pre-processors: they are applied here.
        inner_context = BlockedContext(context, blocked_attributes={"pre_processors"})
        self.inner = create_input(inner_context, input, metadata, variables=self.variables, purpose=purpose, **kwargs)

    def __repr__(self) -> str:
        return f"WithPreProcessors({self.inner!r})"

    def create_input_state(self, *, dates: list[Date], **kwargs: Any) -> State:
        """Create the wrapped input's state, then run the pre-processors on it."""
        state = self.inner.create_input_state(dates=dates, **kwargs)
        if not self.pre_processors:
            return state

        fields = state_to_fieldlist(state, dates)
        LOG.info("%s: running pre-processors on %d field(s) at %d time(s)", self, len(fields), len(dates))
        processed = self.pre_process({**state, "fields": fields})
        new_state = fieldlist_to_state(processed["fields"], state, dates)
        new_state["_input"] = self
        return new_state

    def load_forcings_state(self, *, dates: list[Date], current_state: State) -> State:
        """Forcings come from the wrapped input, without pre-processing."""
        return self.inner.load_forcings_state(dates=dates, current_state=current_state)

    def default_initial_date(self):
        return self.inner.default_initial_date()
