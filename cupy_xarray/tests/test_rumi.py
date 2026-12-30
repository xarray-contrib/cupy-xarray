"""
Tests for xarray 'rumi' backend engine.
"""

import datetime as dt
from urllib.request import Request, urlopen

import cupy as cp
import pandas as pd
import pytest
import xarray as xr

rumi = pytest.importorskip("rumi")

from cupy_xarray.rumi import RumiBackendEntrypoint  # noqa: E402, F401


# %%
def test_entrypoint():
    assert "rumi" in xr.backends.list_engines()


def test_rumi_backend_open_dataset_sen2():
    """
    Ensure that passing engine='rumi' to xarray.open_dataset works to read a 3-D
    (bands, height, width) rumi file (and its external header loaded as bytes) from a
    http url, with 4 bands loaded as separate data_vars.
    """
    header_url = (
        "https://data.source.coop/asterisk-labs/rumi-api-fixtures/headers/s2-00-chunky.header"
    )
    request = Request(url=header_url, headers={"User-Agent": "rumi-example"})
    header: bytes = urlopen(url=request).read()

    with xr.open_dataset(
        filename_or_obj="https://data.source.coop/asterisk-labs/rumi-api-fixtures/data/s2-00-chunky.rumi",
        header=header,
        engine="rumi",
        device_id=0,
    ) as ds:
        assert isinstance(ds.to_array().data, cp.ndarray)
        assert ds.to_array().dtype == "uint16"
        assert ds.sizes == {"time": 1, "y": 512, "x": 512}
        assert ds.data_vars.keys() == {"B2", "B3", "B4", "B8"}
        assert ds.time.data[0] == pd.Interval(
            pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")
        )
        assert ds.x.min() == 384425.0
        assert ds.x.max() == 389535.0
        assert ds.y.min() == 3947065.0
        assert ds.y.max() == 3952175.0
        assert ds.B2.attrs == {
            "description": "Blue, 496.6nm (S2A) / 492.1nm (S2B)",
            "raster:sampling": "area",
        }


def test_rumi_backend_open_dataset_sen1():
    """
    Ensure that passing engine='rumi' to xarray.open_dataset works to read a 3-D
    (bands, height, width) rumi file (and its external header loaded as bytes) from a
    http url, with 2 bands loaded as separate data_vars.
    """
    header_url = "https://data.source.coop/asterisk-labs/rumi-api-fixtures/headers/s1-00.header"
    request = Request(url=header_url, headers={"User-Agent": "rumi-example"})
    header: bytes = urlopen(url=request).read()

    with xr.open_dataset(
        filename_or_obj="https://data.source.coop/asterisk-labs/rumi-api-fixtures/data/s1-00.rumi",
        header=header,
        engine="rumi",
        device_id=0,
    ) as ds:
        assert isinstance(ds.to_array().data, cp.ndarray)
        assert ds.to_array().dtype == "int16"
        assert ds.sizes == {"time": 1, "y": 512, "x": 512}
        assert ds.data_vars.keys() == {"VV", "VH"}
        assert ds.time.data[0] == pd.Interval(
            pd.Timestamp("2023-01-01"), pd.Timestamp("2024-01-01")
        )
        assert ds.x.min() == 0
        assert ds.x.max() == 511
        assert ds.y.min() == 0
        assert ds.y.max() == 511
        assert ds.VH.attrs == {
            "description": "vertical transmit, horizontal receive backscatter, dB",
            "raster:sampling": "area",
        }


def test_rumi_backend_open_dataarray_era5():
    """
    Ensure that passing engine='rumi' to xarray.open_dataarray works to read a 4-D
    (time, vars, height, width) rumi file (and its external header loaded as bytes)
    from a http url, with the single 't2m' variable loaded.
    """
    header_url = (
        "https://data.source.coop/asterisk-labs/rumi-api-fixtures/headers/era5-t2m-00-time.header"
    )
    request = Request(url=header_url, headers={"User-Agent": "rumi-example"})
    header: bytes = urlopen(url=request).read()

    with xr.open_dataarray(
        filename_or_obj="https://data.source.coop/asterisk-labs/rumi-api-fixtures/data/era5-t2m-00-time.rumi",
        header=header,
        engine="rumi",
        device_id=0,
    ) as da:
        # da=dataarray
        assert isinstance(da.data, cp.ndarray)
        assert da.dtype == "uint16"
        assert da.name == "t2m"
        assert da.sizes == {"time": 24, "y": 721, "x": 1440}
        assert all(da.time.dt.date == dt.date(2023, 1, 15))  # ensure .dt accessor works
        assert da.x.min() == 0
        assert da.x.max() == 1439
        assert da.y.min() == 0
        assert da.y.max() == 720
        assert da.attrs == {
            "description": "2 metre air temperature, K",
            "raster:sampling": "area",
        }
