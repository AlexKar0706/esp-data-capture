#!/usr/bin/env python3
from pathlib import Path
import re
import math

import pandas as pd
import matplotlib.pyplot as plt


# =========================
# CONFIG
# =========================
DATA_DIR = Path("esp_data")
GRAPHS_DIR = Path("graphs")

CSV_COLUMNS = ["Boot Time(ms)", "ToF(mm)", "US(mm)", "IR(mm)", "Cm(id)"]
ID_CSV_COLUMNS = ["Boot Time(ms)", "ToF(id)", "US(id)", "IR(id)", "Cm(id)", "Cm(score)"]

CM_LABELS = {
    0: "empty",
    1: "almost empty",
    2: "half",
    3: "almost full",
    4: "full",
}

GLASS_HEIGHTS_MM = {
    1: (70.0 + 15.0),
    2: (80.0 + 15.0),
    3: (75.0 + 15.0),
}

# Raw sensor smoothing window
SMOOTH_WINDOW = 5

# Level stabilization window
LEVEL_WINDOW = 7


# =========================
# HELPERS
# =========================

def is_id_format_file(csv_path: Path) -> bool:
    return "_id_" in csv_path.stem

def extract_glass_id(csv_path: Path) -> int | None:
    match = re.search(r"_g(\d)_", csv_path.stem)
    if not match:
        return None
    return int(match.group(1))


def get_glass_height_mm(csv_path: Path) -> float:
    glass_id = extract_glass_id(csv_path)
    if glass_id is None or glass_id not in GLASS_HEIGHTS_MM:
        raise ValueError(
            f"{csv_path.name}: cannot determine glass type from filename. "
            f"Expected '_g1_', '_g2_' or '_g3_'."
        )
    return GLASS_HEIGHTS_MM[glass_id]


def clamp(value: int, low: int, high: int) -> int:
    return max(low, min(high, value))


def smooth_series(series: pd.Series, window: int = SMOOTH_WINDOW) -> pd.Series:
    """
    Smooth raw numeric signal with centered moving average.
    """
    return series.rolling(window=window, center=True, min_periods=1).mean()


def majority_filter(series: pd.Series, window: int = LEVEL_WINDOW) -> pd.Series:
    """
    Stabilize discrete levels using majority vote in a moving window.
    """
    filtered = series.rolling(window=window, center=True, min_periods=1).apply(
        lambda x: pd.Series(x).round().value_counts().idxmax(),
        raw=False
    )
    return filtered.round().astype(int)


def load_csv(csv_path: Path) -> pd.DataFrame:
    df = pd.read_csv(csv_path)

    if is_id_format_file(csv_path):
        required_columns = ID_CSV_COLUMNS
    else:
        required_columns = CSV_COLUMNS

    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"{csv_path.name}: missing columns: {missing}")

    for col in required_columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna(subset=required_columns).copy()
    df["Time(s)"] = df["Boot Time(ms)"] / 1000.0
    return df.reset_index(drop=True)


# =========================
# PLOT 1: RAW SENSORS
# =========================

def save_sensor_plot(df: pd.DataFrame, out_path: Path) -> None:
    plt.figure(figsize=(12, 6))
    plt.plot(df["Time(s)"], df["ToF(mm)"], label="ToF(mm)")
    plt.plot(df["Time(s)"], df["US(mm)"], label="US(mm)")
    plt.plot(df["Time(s)"], df["IR(mm)"], label="IR(mm)")

    plt.xlabel("Time (s)")
    plt.ylabel("Distance (mm)")
    plt.title("Sensors over Time")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =========================
# PLOT 2: CAMERA OUTPUT
# =========================

def save_camera_plot(df: pd.DataFrame, out_path: Path) -> None:
    valid_ids = sorted(CM_LABELS.keys())
    df_cam = df[df["Cm(id)"].isin(valid_ids)].copy()

    cm_smoothed = majority_filter(df_cam["Cm(id)"].astype(int), window=LEVEL_WINDOW)

    plt.figure(figsize=(12, 6))
    plt.plot(df_cam["Time(s)"], cm_smoothed, marker="o", linestyle="-")

    plt.xlabel("Time (s)")
    plt.ylabel("Model Output")
    plt.title("Camera Model Output over Time")
    plt.yticks(valid_ids, [CM_LABELS[i] for i in valid_ids])
    plt.ylim(-0.2, 4.2)
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =========================
# LEVEL CONVERSION
# =========================

def sensor_series_to_levels(series: pd.Series, glass_height_mm: float) -> pd.Series:
    """
    Convert sensor distance series to fill levels 0..4.

    Assumption:
    - first sample is the empty-glass baseline
    - as water fills, measured distance decreases
    - filled height = baseline - current_value
    - filled height is clamped to [0, glass_height_mm]
    - the glass height is divided into 5 equal segments
    """
    baseline = float(series.iloc[0])
    segment = glass_height_mm / 5.0

    levels = []
    for value in series:
        filled_height = baseline - float(value)
        filled_height = max(0.0, min(glass_height_mm, filled_height))

        level = int(math.floor(filled_height / segment))
        level = clamp(level, 0, 4)
        levels.append(level)

    return pd.Series(levels, index=series.index)


def build_levels_dataframe(df: pd.DataFrame, glass_height_mm: float) -> pd.DataFrame:
    result = pd.DataFrame()
    result["Time(s)"] = df["Time(s)"]

    # Smooth raw sensor values first
    tof_smoothed = smooth_series(df["ToF(mm)"], window=SMOOTH_WINDOW)
    us_smoothed = smooth_series(df["US(mm)"], window=SMOOTH_WINDOW)
    ir_smoothed = smooth_series(df["IR(mm)"], window=SMOOTH_WINDOW)

    # Convert to discrete levels
    result["ToF level"] = sensor_series_to_levels(tof_smoothed, glass_height_mm)
    result["US level"] = sensor_series_to_levels(us_smoothed, glass_height_mm)
    result["IR level"] = sensor_series_to_levels(ir_smoothed, glass_height_mm)

    cm = pd.to_numeric(df["Cm(id)"], errors="coerce").fillna(0).astype(int).clip(lower=0, upper=4)
    result["Cm level"] = cm

    # Stabilize discrete levels
    for col in ["ToF level", "US level", "IR level", "Cm level"]:
        result[col] = majority_filter(result[col], window=LEVEL_WINDOW)

    return result

def save_id_levels_plot(df: pd.DataFrame, out_path: Path) -> None:
    """
    Plot MCU-classified sensor IDs:
    ToF(id), US(id), IR(id), Cm(id)

    Cm(score) is not plotted here, but it is loaded and available.
    """
    valid_ids = sorted(CM_LABELS.keys())

    plot_df = pd.DataFrame()
    plot_df["Time(s)"] = df["Time(s)"]

    plot_df["ToF level"] = df["ToF(id)"].astype(int).clip(lower=0, upper=4)
    plot_df["US level"] = df["US(id)"].astype(int).clip(lower=0, upper=4)
    plot_df["IR level"] = df["IR(id)"].astype(int).clip(lower=0, upper=4)

    # Camera may output 9, meaning invalid / unknown / no result.
    # Replace 9 with NaN so it does not distort the plot.
    cm = df["Cm(id)"].astype(int)
    cm = cm.where(cm.isin(valid_ids))
    plot_df["Cm level"] = cm

    # Stabilize class outputs
    for col in ["ToF level", "US level", "IR level"]:
        plot_df[col] = majority_filter(plot_df[col], window=LEVEL_WINDOW)

    plt.figure(figsize=(12, 6))
    plt.plot(plot_df["Time(s)"], plot_df["ToF level"], label="ToF(id)")
    plt.plot(plot_df["Time(s)"], plot_df["US level"], label="US(id)")
    plt.plot(plot_df["Time(s)"], plot_df["IR level"], label="IR(id)")
    plt.plot(plot_df["Time(s)"], plot_df["Cm level"], label="Cm(id)", marker="o", linestyle="-")

    plt.xlabel("Time (s)")
    plt.ylabel("Fill Level")
    plt.title("MCU Classified Fill Levels over Time")
    plt.yticks(valid_ids, [CM_LABELS[i] for i in valid_ids])
    plt.ylim(-0.2, 4.2)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

# =========================
# PLOT 3: ALL LEVELS
# =========================

def save_levels_plot(df: pd.DataFrame, csv_path: Path, out_path: Path) -> None:
    glass_id = extract_glass_id(csv_path)
    glass_height_mm = get_glass_height_mm(csv_path)

    levels_df = build_levels_dataframe(df, glass_height_mm)

    plt.figure(figsize=(12, 6))
    plt.plot(levels_df["Time(s)"], levels_df["ToF level"], label="ToF level")
    plt.plot(levels_df["Time(s)"], levels_df["US level"], label="US level")
    plt.plot(levels_df["Time(s)"], levels_df["IR level"], label="IR level")
    # plt.plot(levels_df["Time(s)"], levels_df["Cm level"], label="Cm level")

    y_ticks = sorted(CM_LABELS.keys())
    y_labels = [CM_LABELS[i] for i in y_ticks]

    plt.xlabel("Time (s)")
    plt.ylabel("Fill Level")
    plt.title(f"Fill Levels over Time (glass g{glass_id}, height {glass_height_mm:.0f} mm)")
    plt.yticks(y_ticks, y_labels)
    plt.ylim(-0.2, 4.2)
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()


# =========================
# PROCESS ONE FILE
# =========================

def process_csv(csv_path: Path) -> None:
    df = load_csv(csv_path)

    out_dir = GRAPHS_DIR / csv_path.stem
    out_dir.mkdir(parents=True, exist_ok=True)

    if is_id_format_file(csv_path):
        save_id_levels_plot(df, out_dir / "levels.png")
        print(f"Processed ID-format file: {csv_path}")
        print(f"  Saved: {out_dir / 'levels.png'}")
    else:
        sensors_path = out_dir / "sensors.png"
        camera_path = out_dir / "camera.png"
        levels_path = out_dir / "levels.png"

        save_sensor_plot(df, sensors_path)
        save_camera_plot(df, camera_path)
        save_levels_plot(df, csv_path, levels_path)

        print(f"Processed raw-format file: {csv_path}")
        print(f"  Saved: {sensors_path}")
        print(f"  Saved: {camera_path}")
        print(f"  Saved: {levels_path}")


# =========================
# MAIN
# =========================

def main() -> None:
    csv_files = sorted(DATA_DIR.glob("*.csv"))

    if not csv_files:
        print(f"No CSV files found in: {DATA_DIR.resolve()}")
        return

    for csv_path in csv_files:
        try:
            process_csv(csv_path)
        except Exception as e:
            print(f"Failed to process {csv_path.name}: {e}")


if __name__ == "__main__":
    main()