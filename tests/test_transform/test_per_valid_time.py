"""Tests for PerValidTime and the multi-time use of the station nudging chain."""

import threading
from datetime import datetime
from datetime import timedelta

import earthkit.data as ekd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from anemoi.transform.fields import new_field_from_numpy
from anemoi.transform.fields import new_fieldlist_from_list
from anemoi.transform.filter import Filter
from anemoi.transform.filters import filter_registry
from pyproj import Transformer

from anemoi_plugins_meteoswiss.transform.filters import nudging
from anemoi_plugins_meteoswiss.transform.filters.nudging import NudgeTowardObservation
from anemoi_plugins_meteoswiss.transform.filters.per_valid_time import PerValidTime

TIMES = [datetime(2024, 1, 1, 2, 0), datetime(2024, 1, 1, 2, 50), datetime(2024, 1, 1, 3, 0)]
NUDGED = ["T_2M", "TD_2M", "U_10M", "V_10M", "PMSL", "PS"]
ECMWF = {"T_2M": "2t", "TD_2M": "2d", "U_10M": "10u", "V_10M": "10v", "PMSL": "msl", "PS": "sp"}
BACKGROUND = {"T_2M": 275.0, "TD_2M": 270.0, "U_10M": 2.0, "V_10M": -1.0, "PMSL": 101300.0, "PS": 95000.0}


@pytest.fixture(autouse=True)
def _fresh_static_cache():
    nudging.clear_static_cache()
    yield
    nudging.clear_static_cache()


def _fields(times=TIMES, extra=("CLCT", "TOT_PREC_10M"), n_cells=None, rng=None):
    """In-memory fields: the nudged variables plus untouched ones, at every time."""
    rng = rng or np.random.default_rng(0)
    records = []
    for t in times:
        for name in [*NUDGED, *extra]:
            base = BACKGROUND.get(name, 1.0)
            ymd, hm = int(t.strftime("%Y%m%d")), int(t.strftime("%H%M"))
            records.append(
                dict(
                    shortName=name,
                    param=name,
                    levtype="sfc",
                    valid_datetime=t.isoformat(),
                    date=ymd,
                    time=hm,
                    step=0,
                    validityDate=ymd,
                    validityTime=hm,
                    dataDate=ymd,
                    dataTime=hm,
                    values=base + rng.normal(0, 0.5, n_cells),
                )
            )
    return ekd.from_source("list-of-dicts", records)


@pytest.fixture
def grid_and_stations(tmp_path):
    """A small synthetic ICON-like grid (extpar file), 6 stations, a d_eff cache
    (Euclidean distances) and one station file per time."""
    rng = np.random.default_rng(42)
    lats = np.linspace(46.5, 47.3, 20)
    lons = np.linspace(7.0, 8.6, 20)
    lat2d, lon2d = np.meshgrid(lats, lons, indexing="ij")
    clat, clon = lat2d.ravel(), lon2d.ravel()
    n_cells = clat.size
    orog = rng.uniform(300, 1500, n_cells).astype(np.float32)
    extpar = tmp_path / "extpar.nc"
    xr.Dataset(
        {
            "clat": ("cell", np.radians(clat).astype(np.float32)),
            "clon": ("cell", np.radians(clon).astype(np.float32)),
            "topography_c": ("cell", orog),
        }
    ).to_netcdf(extpar)

    sta_ids = ["AAA", "BBB", "CCC", "DDD", "EEE", "FFF"]
    st_lat = np.array([46.7, 46.9, 47.1, 46.8, 47.0, 47.2])
    st_lon = np.array([7.3, 7.6, 7.9, 8.1, 8.3, 7.2])
    st_elev = np.array([500.0, 800.0, 450.0, 1200.0, 600.0, 700.0])

    tr = Transformer.from_crs("EPSG:4326", "EPSG:2056", always_xy=True)
    gx, gy = tr.transform(clon, clat)
    sx, sy = tr.transform(st_lon, st_lat)
    grid_xy = np.c_[gx, gy] / 1000.0
    sta_xy = np.c_[sx, sy] / 1000.0
    d_poi = np.sqrt(((grid_xy[:, None, :] - sta_xy[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    d_sta = np.sqrt(((sta_xy[:, None, :] - sta_xy[None, :, :]) ** 2).sum(-1)).astype(np.float32)
    np.fill_diagonal(d_sta, np.inf)
    d_eff = tmp_path / "d_eff.nc"
    xr.Dataset(
        {
            "d_eff_poi": (("poi", "sta"), d_poi),
            "d_eff_sta": (("sta_i", "sta"), d_sta),
        },
        coords={"poi": np.arange(n_cells), "sta": sta_ids, "sta_i": sta_ids},
        attrs={"MAX_DIST_KM": 60.0},
    ).to_netcdf(d_eff)

    obs_dir = tmp_path / "observation"
    obs_dir.mkdir()
    for k, t in enumerate(TIMES):
        df = pd.DataFrame(
            {
                ECMWF[name]: BACKGROUND[name] + rng.normal(1.0 + k, 0.3, len(sta_ids))
                for name in NUDGED
            },
            index=pd.Index(sta_ids, name="station"),
        )
        df["latitude"], df["longitude"], df["elevation"] = st_lat, st_lon, st_elev
        df.to_parquet(obs_dir / f"obs_{t:%Y%m%d%H%M}.parquet")

    return dict(extpar=str(extpar), d_eff=str(d_eff), obs_dir=obs_dir, n_cells=n_cells)


def _nudge_params(paths, obs_path):
    return dict(
        obs_path=obs_path,
        d_eff_file=paths["d_eff"],
        icon_orog_file=paths["extpar"],
        nudge_variables=NUDGED,
        weight_power=2.0,
        max_dist=50000.0,
        use_reliability_check=True,
        number_of_std=5.0,
        reliability_min_dist_frac=0.03,
        run_mode="devt",
    )


def _by_key(fields):
    return {(f.metadata("shortName"), f.datetime()["valid_time"]): f for f in fields}


def test_per_valid_time_matches_single_time_nudging(grid_and_stations):
    """Every time is nudged exactly as the filter nudges a single-time input,
    each with its own station file; other fields are passed through as they are."""
    paths = grid_and_stations
    data = _fields(n_cells=paths["n_cells"])

    wrapper = PerValidTime(
        filters=[
            {
                "nudge_toward_observation": _nudge_params(
                    paths, str(paths["obs_dir"] / "obs_{valid_time:%Y%m%d%H%M}.parquet")
                )
            }
        ]
    )
    result = _by_key(wrapper.forward(data))
    assert len(result) == len(data)

    original = _by_key(data)
    for t in TIMES:
        single = new_fieldlist_from_list([f for f in data if f.datetime()["valid_time"] == t])
        direct = NudgeTowardObservation(**_nudge_params(paths, str(paths["obs_dir"] / f"obs_{t:%Y%m%d%H%M}.parquet")))
        expected = _by_key(direct.forward(single))
        for name in NUDGED:
            got = result[(name, t)].to_numpy(flatten=True)
            np.testing.assert_array_equal(got, expected[(name, t)].to_numpy(flatten=True))
            assert not np.array_equal(got, original[(name, t)].to_numpy(flatten=True)), f"{name} at {t} not nudged"
        for name in ("CLCT", "TOT_PREC_10M"):
            assert result[(name, t)] is original[(name, t)]


def test_nudging_alone_still_nudges_only_one_time(grid_and_stations):
    """Without the wrapper, the filter keeps its behaviour: on a multi-time input
    it nudges the first field's valid time only (run_mode devt)."""
    paths = grid_and_stations
    data = _fields(n_cells=paths["n_cells"])
    filt = NudgeTowardObservation(**_nudge_params(paths, str(paths["obs_dir"] / f"obs_{TIMES[0]:%Y%m%d%H%M}.parquet")))
    result = _by_key(filt.forward(data))
    original = _by_key(data)
    for name in NUDGED:
        assert not np.array_equal(result[(name, TIMES[0])].values, original[(name, TIMES[0])].values)
        for t in TIMES[1:]:
            assert result[(name, t)] is original[(name, t)]


def test_static_data_is_shared_and_read_only(grid_and_stations):
    """Instances reading the same files share the extpar, grid and d_eff arrays."""
    paths = grid_and_stations
    obs = str(paths["obs_dir"] / f"obs_{TIMES[0]:%Y%m%d%H%M}.parquet")
    a = NudgeTowardObservation(**_nudge_params(paths, obs))
    b = NudgeTowardObservation(**_nudge_params(paths, obs))
    assert a._icon_orog is b._icon_orog
    assert a._grid_xy_km is b._grid_xy_km
    assert a._grid_tree is b._grid_tree
    cache_a = next(iter(a._d_eff_caches.values()))
    cache_b = next(iter(b._d_eff_caches.values()))
    assert cache_a is cache_b
    assert a._wgs84_to_lv95 is not b._wgs84_to_lv95
    for array in (a._icon_orog, a._lat_icon, a._grid_xy_km, cache_a["d_eff_poi_full"].values):
        assert not array.flags.writeable


def test_shared_d_eff_cache_still_checks_max_dist(grid_and_stations):
    """The max_dist check runs for every instance, also when the cache is reused."""
    paths = grid_and_stations
    obs = str(paths["obs_dir"] / f"obs_{TIMES[0]:%Y%m%d%H%M}.parquet")
    NudgeTowardObservation(**_nudge_params(paths, obs))
    params = _nudge_params(paths, obs) | {"max_dist": 80000.0}
    with pytest.raises(ValueError, match="exceeds the max_dist"):
        NudgeTowardObservation(**params)


class _Recorder(Filter):
    """Test filter: records its parameter and thread, adds `offset` to T_2M."""

    calls: list = []

    def __init__(self, tag: str, offset: float = 0.0, fail_at: str = None):
        self.tag, self.offset, self.fail_at = tag, offset, fail_at
        super().__init__()

    def forward(self, data):
        t = data[0].datetime()["valid_time"]
        _Recorder.calls.append((self.tag, t, threading.current_thread().name))
        if self.fail_at and t.isoformat() == self.fail_at:
            raise RuntimeError(f"failure at {t}")
        out = []
        for f in data:
            if f.metadata("shortName") == "T_2M" and self.offset:
                f = new_field_from_numpy(f.to_numpy(flatten=True) + self.offset, template=f)
            out.append(f)
        return new_fieldlist_from_list(out)


@pytest.fixture
def recorder():
    if not filter_registry.is_registered("test-recorder"):
        filter_registry.register("test-recorder")(_Recorder)
    _Recorder.calls = []
    return _Recorder


def test_per_valid_time_formats_parameters_and_keeps_order(recorder):
    data = _fields(n_cells=4)
    wrapper = PerValidTime(filters=[{"test_recorder": {"tag": "obs_{valid_time:%H%M}", "offset": 1.0}}])
    result = wrapper.forward(data)

    assert sorted(tag for tag, _, _ in recorder.calls) == ["obs_0200", "obs_0250", "obs_0300"]
    assert len({thread for _, _, thread in recorder.calls}) == 3  # one thread per time
    assert [(f.metadata("shortName"), f.datetime()["valid_time"]) for f in result] == [
        (f.metadata("shortName"), f.datetime()["valid_time"]) for f in data
    ]
    for before, after in zip(data, result):
        if before.metadata("shortName") == "T_2M":
            np.testing.assert_allclose(after.to_numpy(flatten=True), before.to_numpy(flatten=True) + 1.0)
        else:
            assert after is before


def test_per_valid_time_reuses_chains_and_runs_filters_in_order(recorder):
    data = _fields(times=TIMES[:1], n_cells=4)
    wrapper = PerValidTime(
        filters=[{"test_recorder": {"tag": "first"}}, {"test_recorder": {"tag": "second"}}], max_workers=1
    )
    wrapper.forward(data)
    chain = wrapper._chains[TIMES[0]]
    wrapper.forward(data)
    assert wrapper._chains[TIMES[0]] is chain
    assert [tag for tag, _, _ in recorder.calls] == ["first", "second", "first", "second"]


def test_per_valid_time_raises_failure_of_one_time(recorder):
    data = _fields(n_cells=4)
    wrapper = PerValidTime(filters=[{"test_recorder": {"tag": "x", "fail_at": TIMES[1].isoformat()}}])
    with pytest.raises(RuntimeError, match="failure at"):
        wrapper.forward(data)


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"filters": []}, "at least one filter"),
        ({"filters": [{"a": {}, "b": {}}]}, "single"),
        ({"filters": [{"keep": {}}], "max_workers": 0}, "max_workers"),
    ],
)
def test_per_valid_time_invalid_config(kwargs, match):
    with pytest.raises(ValueError, match=match):
        PerValidTime(**kwargs)


def test_per_valid_time_copies_grib_metadata():
    """The in-memory copies keep the metadata the observation filters read."""
    from anemoi_plugins_meteoswiss.transform.filters.per_valid_time import _in_memory_copy

    field = _fields(times=TIMES[2:], extra=(), n_cells=3)[0]
    copy = _in_memory_copy(field)
    for key in ("shortName", "validityDate", "validityTime", "dataDate", "dataTime"):
        assert copy.metadata(key) == field.metadata(key)
    assert copy.datetime()["valid_time"] == TIMES[2]
    np.testing.assert_array_equal(copy.values, field.values)
    assert TIMES[2] - timedelta(0) == copy.datetime()["valid_time"]
