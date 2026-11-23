"""Ithaca-area members of NLR's 2006 simulated New York PV archive."""
import csv
import hashlib
import io
import zipfile
from datetime import datetime, timedelta
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

SOURCE_PAGE = "https://www.nlr.gov/grid/solar-power-data"
ARCHIVE = "https://www.nlr.gov/docs/libraries/grid/ny-pv-2006.zip"
ARCHIVE_SHA256 = "318ffccd027eed553e048827c2fee5aa6e24eb0734257ba1d4ad50e952be5f12"
MEMBERS = {
    "Actual_42.45_-76.45_2006_DPV_18MW_5_Min.csv":
        "42a05627f13290fe064c836f06288bdcccffee472157ec7a25b82cc62680af2f",
    "DA_42.45_-76.45_2006_DPV_18MW_60_Min.csv":
        "45221ecb23b9b934216773ed54b99c6e9b4e2704643837d660634f5cfb55cfbf",
}
LOCAL_ARCHIVE = Path(__file__).resolve().parents[1] / "data" / "pv" / "ithaca_2006.zip"
START = datetime(2006, 1, 1)
SOURCE_CAPACITY_MW = 18


def check_digest(raw, expected):
    if hashlib.sha256(raw).hexdigest() != expected:
        raise ValueError("Source checksum mismatch")


def download_source(target=LOCAL_ARCHIVE):
    request = Request(ARCHIVE, headers={"User-Agent": "Mozilla/5.0", "Referer": SOURCE_PAGE})
    with urlopen(request, timeout=90) as response:
        raw = response.read()
    check_digest(raw, ARCHIVE_SHA256)
    with zipfile.ZipFile(io.BytesIO(raw)) as upstream:
        chosen = {name: upstream.read(name) for name in MEMBERS}
    for name, data in chosen.items():
        check_digest(data, MEMBERS[name])
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name, data in chosen.items():
            archive.writestr(name, data)


def read_series(raw, minutes):
    reader = csv.DictReader(io.StringIO(raw.decode("ascii")))
    if reader.fieldnames != ["LocalTime", "Power(MW)"]:
        raise ValueError("Unexpected PV file schema")
    interval = timedelta(minutes=minutes)
    expected_time = START
    values = []
    for row in reader:
        if row["LocalTime"] != expected_time.strftime("%m/%d/%y %H:%M"):
            raise ValueError(f"Missing or misaligned slot at {expected_time}")
        values.append(float(row["Power(MW)"]))
        expected_time += interval
    if expected_time != datetime(2007, 1, 1):
        raise ValueError("Expected a complete 2006 calendar year")
    power = np.asarray(values) / SOURCE_CAPACITY_MW
    if not np.all(np.isfinite(power) & (power >= 0) & (power <= 1)):
        raise ValueError("PV output outside source nameplate range")
    return power


def load_source(path=LOCAL_ARCHIVE):
    """Unit-nameplate output on 5-minute slots and hourly DA held over each hour."""
    with zipfile.ZipFile(path) as archive:
        raw = [archive.read(name) for name in MEMBERS]
    for data, digest in zip(raw, MEMBERS.values()):
        check_digest(data, digest)
    actual = read_series(raw[0], 5)
    day_ahead = read_series(raw[1], 60)
    return actual, np.repeat(day_ahead, 12)
