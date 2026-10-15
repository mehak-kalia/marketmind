from datetime import time as dtime
from zoneinfo import ZoneInfo

import pandas as pd


def decision_ts(date, cfg: dict) -> pd.Timestamp:
    """UTC timestamp of the decision moment on trading date `date`."""
    h, m = cfg["timing"]["decision_time"].split(":")
    d = pd.Timestamp(date).date()
    local = pd.Timestamp.combine(pd.Timestamp(d), dtime(int(h), int(m))).tz_localize(ZoneInfo(cfg["timing"]["tz"]))
    return local.tz_convert("UTC")


def to_utc(ts) -> pd.Timestamp:
    t = pd.Timestamp(ts)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")



def ist_to_utc(naive_ist, tz: str = "Asia/Kolkata") -> pd.Timestamp:
    return pd.Timestamp(naive_ist).tz_localize(ZoneInfo(tz)).tz_convert("UTC")