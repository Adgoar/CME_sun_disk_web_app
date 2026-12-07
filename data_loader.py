"""
data_loader.py
--------------
Reads the observations Excel file and filters it. No GUI code in here, so the
same functions can be reused later by a web page.

Needs: pandas, openpyxl  (pip install pandas openpyxl)
"""

import datetime
import re

import numpy as np
import pandas as pd

# Standard solar convention: West is positive longitude, so West features
# appear on the RIGHT of the face-on disk. Set to True to flip East/West.
EAST_IS_POSITIVE = False

_POSITION = re.compile(r"^\s*([NS])\s*(\d{1,2})\s*([EW])\s*(\d{1,2})\s*$",
                       re.IGNORECASE)

# Columns that are not "value" columns
_NON_VALUE_COLUMNS = ("Date", "Coordinates", "lon", "lat",
                      "Year", "Month", "Longitude", "Latitude")


def parse_position(text):
    """
    'S28E11' -> (lon, lat) in degrees.  Unreadable input -> (nan, nan).
    N is +lat, S is -lat.  E/W sign follows EAST_IS_POSITIVE.
    """
    match = _POSITION.match(str(text))
    if not match:
        return (np.nan, np.nan)
    ns, lat, ew, lon = match.groups()
    lat = float(lat) * (1 if ns.upper() == "N" else -1)
    east_sign = 1 if EAST_IS_POSITIVE else -1
    lon = float(lon) * (east_sign if ew.upper() == "E" else -east_sign)
    return (lon, lat)


def load_observations(path, sheet_name=0):
    """
    Read the Excel file and return a DataFrame with:
      Date, Coordinates, <the other original columns>, lon, lat
    Rows whose Coordinates are missing or unreadable are dropped.
    """
    df = pd.read_excel(path, sheet_name=sheet_name)
    df = df.rename(columns={"LASCO CME onset": "Date"})
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")

    lonlat = df["Coordinates"].apply(parse_position)
    df["lon"] = lonlat.str[0]
    df["lat"] = lonlat.str[1]

    df = df.dropna(subset=["lon", "lat"]).reset_index(drop=True)
    return df


def value_columns(df):
    """Columns that can be filtered with 'greater than <threshold>'."""
    return [c for c in df.columns if c not in _NON_VALUE_COLUMNS]


_CLOCK = re.compile(r"^(\d+):(\d{1,2})(?::(\d{1,2}(?:\.\d+)?))?$")


def to_seconds(value):
    """
    Convert a time value to seconds. Understands:
      datetime.time / datetime / Timestamp  -> seconds since midnight
      timedelta                             -> total seconds
      text 'hh:mm:ss' or 'hh:mm'            -> seconds
      plain numbers (or numeric text)       -> taken as seconds
    Anything else (blank, '-', unreadable) -> NaN.
    """
    if value is None:
        return np.nan
    try:
        if pd.isna(value):
            return np.nan
    except (TypeError, ValueError):
        pass

    if isinstance(value, (datetime.datetime, datetime.time)):
        return (value.hour * 3600 + value.minute * 60 + value.second
                + value.microsecond / 1e6)
    if isinstance(value, datetime.timedelta):
        return value.total_seconds()
    if isinstance(value, (int, float, np.integer, np.floating)):
        return float(value)

    text = str(value).strip()
    match = _CLOCK.match(text)
    if match:
        h, m, s = match.groups()
        return int(h) * 3600 + int(m) * 60 + float(s or 0)
    try:
        return float(text)
    except ValueError:
        return np.nan


def filter_data(df, date_from=None, date_to=None,
                lon_min=None, lon_max=None,
                lat_min=None, lat_max=None,
                value_cols=(), min_value=0):
    """
    Return the rows of df that pass every filter that is set (not None).

    date_from / date_to : inclusive, pandas Timestamps
    lon_*, lat_*        : inclusive limits in degrees
    value_cols          : time columns (hh:mm:ss) whose value must be
                          greater than min_value
    min_value           : threshold in seconds (default 0 = 00:00:00)
    """
    mask = pd.Series(True, index=df.index)

    if date_from is not None:
        mask &= df["Date"] >= date_from
    if date_to is not None:
        mask &= df["Date"] <= date_to
    if lon_min is not None:
        mask &= df["lon"] >= lon_min
    if lon_max is not None:
        mask &= df["lon"] <= lon_max
    if lat_min is not None:
        mask &= df["lat"] >= lat_min
    if lat_max is not None:
        mask &= df["lat"] <= lat_max
    for col in value_cols:
        mask &= df[col].map(to_seconds) > min_value

    return df[mask]
