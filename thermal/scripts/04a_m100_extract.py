"""Extract only the metrics we need from one M100 ExaData monthly tarball.

Usage (from the project folder):
    python -I thermal/scripts/04a_m100_extract.py data/m100/21-04.tar data/m100/extracted

Reads the tar as a stream and writes only the wanted metric folders. Also writes
manifest.csv listing every member of the tar (path, size), for reference.
Safety: the tar is downloaded data, so only regular files with the expected
'year_month=*/plugin=*/metric=*/' layout are written, using tarfile's 'data' filter.
"""
import csv
import sys
import tarfile
from pathlib import Path

WANTED = {
    "ipmi_pub": {"ambient", "total_power", "pcie"} | {f"fan{x}_{y}" for x in range(4) for y in range(2)},
    "vertiv_pub": {"Return_Air_Temperature", "Supply_Air_Temperature", "Fan_Speed",
                   "Compressor_Utilization", "Supply_Air_Temperature_Set_Point"},
    "logics_pub": {"Tot_ict", "Tot_cdz", "Tot_chiller", "Tot_qpompe", "Tot", "Pue"},
    "weather_pub": None,  # None = all metrics of the plugin (it is small)
}


def wanted(name: str) -> bool:
    parts = name.split("/")
    if len(parts) < 4 or ".." in parts or name.startswith("/"):
        return False
    if not (parts[1].startswith("plugin=") and parts[2].startswith("metric=")):
        return False
    plugin, metric = parts[1][len("plugin="):], parts[2][len("metric="):]
    if plugin not in WANTED:
        return False
    return WANTED[plugin] is None or metric in WANTED[plugin]


def main(tar_path: str, out_dir: str) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    n_written, bytes_written = 0, 0
    with open(out / "manifest.csv", "w", newline="") as mf, open(tar_path, "rb") as fh, \
            tarfile.open(fileobj=fh, mode="r|") as tf:
        w = csv.writer(mf)
        w.writerow(["path", "size"])
        for m in tf:
            w.writerow([m.name, m.size])
            if m.isfile() and wanted(m.name):
                tf.extract(m, path=out, filter="data")
                n_written += 1
                bytes_written += m.size
                print(f"extracted {m.name} ({m.size / 1e6:.1f} MB)", flush=True)
    print(f"done: {n_written} files, {bytes_written / 1e9:.2f} GB -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
