import re
from pathlib import Path

import kagglehub
import pandas as pd

from energy_forecast.constants import KEY_COLUMNS


REQUIRED_COLUMNS = {
    "net_manager",
    "purchase_area",
    "zipcode_from",
    "zipcode_to",
    "num_connections",
    "delivery_perc",
    "perc_of_active_connections",
    "type_of_connection",
    "type_conn_perc",
    "annual_consume",
    "smartmeter_perc",
}


def detect_energy_type(path: Path) -> str:
    lowered = str(path).lower()
    if "gas" in lowered:
        return "gas"
    if "electricity" in lowered or "elek" in lowered or "elec" in lowered:
        return "electricity"
    return "unknown"


def detect_year(path: Path) -> int | None:
    match = re.search(r"(19|20)\d{2}", path.name)
    if match:
        return int(match.group(0))
    for part in path.parts:
        sub = re.search(r"(19|20)\d{2}", part)
        if sub:
            return int(sub.group(0))
    return None


def list_csv_files(root: Path) -> list[Path]:
    return sorted(root.rglob("*.csv"))


def load_dataset(
    dataset_name: str,
    sample_percent: float = 100.0,
    random_state: int = 42,
) -> pd.DataFrame:
    if sample_percent <= 0 or sample_percent > 100:
        raise ValueError("sample_percent must be in (0, 100]")

    dataset_dir = Path(kagglehub.dataset_download(dataset_name))
    csv_files = list_csv_files(dataset_dir)
    if not csv_files:
        raise RuntimeError(f"No CSV files found in {dataset_dir}")

    frames: list[pd.DataFrame] = []
    for csv_path in csv_files:
        year = detect_year(csv_path)
        if year is None:
            continue

        raw = pd.read_csv(csv_path)
        raw.columns = [str(column).strip().lower() for column in raw.columns]
        if not REQUIRED_COLUMNS.issubset(set(raw.columns)):
            continue

        frame = raw[list(REQUIRED_COLUMNS)].copy()
        frame["year"] = year
        frame["energy_type"] = detect_energy_type(csv_path)
        frames.append(frame)

    if not frames:
        raise RuntimeError("No valid files with expected schema were loaded")

    full = pd.concat(frames, ignore_index=True)
    if sample_percent == 100:
        return full

    unique_keys = full[KEY_COLUMNS].drop_duplicates(ignore_index=True)
    key_sample_size = max(1, int(len(unique_keys) * (sample_percent / 100)))
    sampled_keys = unique_keys.sample(n=key_sample_size, random_state=random_state)

    sampled = full.merge(sampled_keys, on=KEY_COLUMNS, how="inner")
    return sampled.reset_index(drop=True)
