import re
from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# =========================
# SETTINGS
# =========================

INPUT_DIR = "esp_data"
OUTPUT_DIR = "analyze_results"

TIME_COL = "Boot Time(ms)"
SENSORS = ["ToF(mm)", "US(mm)", "IR(mm)"]
CAMERA_COL = "Cm(id)"

CLASS_NAMES = {
    0: "empty",
    1: "little",
    2: "half",
    3: "much",
    4: "full",
    9: "thinking",
}

THRESHOLDS = {
    "ToF(mm)": 10,
    "US(mm)": 8,
    "IR(mm)": 20,
}

EXPECTED_FILL_HEIGHTS = {
    "g1": {
        "ToF(mm)": 70.0,
        "US(mm)": 70.0,
        "IR(mm)": 70.0,
    },
    "g2": {
        "ToF(mm)": 80.0,
        "US(mm)": 80.0,
        "IR(mm)": 80.0,
    },
    "g3": {
        "ToF(mm)": 75.0,
        "US(mm)": 75.0,
        "IR(mm)": 75.0,
    },
}

ANALYSIS_PARAMS = {
    "hw": {
        "window_points": 5,
        "min_time_after_start_ms": 500,
        "resample_step_ms": 100,
        "baseline_window_ms": 1000,
        "steady_window_from_end_ms": 4000,
        "max_analysis_time_ms": 44000,
        "smooth_window": 5,
    },
    "cof": {
        "window_points": 5,
        "min_time_after_start_ms": 500,
        "resample_step_ms": 100,
        "baseline_window_ms": 1000,
        "steady_window_from_end_ms": 4000,
        "max_analysis_time_ms": 57000,
        "smooth_window": 5,
    }
}

MODEL_INFERENCE_TIME_MS = 1400.0

RENAMED_CASE_NAME = {
    "c1": "Day lightning case",
    "c2": "Room lamp lightning case",
    "c3": "Darkness case",
}

RENAMED_GLASS_NAME = {
    "g1": "Glass 1",
    "g2": "Glass 2",
    "g3": "Glass 3",
}

RENAMED_LIQUID_NAME = {
    "hw": "Hot Water",
    "cof": "Coffee",
}

DEBUG_CURRENT_TRIAL = False

SAVE_CAMERA_PLOTS = True
SAVE_COMBINED_SENSOR_PLOT = True
SAVE_COMBINED_SENSOR_PLOT_2X2 = True
SAVE_CASE_SUMMARY_PLOTS = True
SAVE_CASE_SUMMARY_PLOTS_2X2 = True
SAVE_BIG_CASE_SENSOR_PLOT = True
SAVE_CASE_CAMERA_PLOTS = True
SAVE_CASE_CAMERA_PLOTS_2X2 = True
SAVE_BIG_CASE_CAMERA_PLOT = True

GRAPHS_LEGEND_FONT_SIZE = 11
GRAPHS_LABELS_FONT_SIZE = 14
GRAPHS_TITLE_FONT_SIZE = 16

# =========================
# FILE PARSING
# =========================

def parse_file_metadata(filepath: Path):
    """
    Parse file name like:
    110426_17-31-07_espdata_c1_g1_hw1.csv
    110426_17-31-07_espdata_c2_g3_cof2.csv
    """
    pattern = r"_c(\d+)_g(\d+)_(hw|cof)(\d+)\.csv$"
    match = re.search(pattern, filepath.name)

    if not match:
        return None

    case_no = match.group(1)
    glass_no = match.group(2)
    liquid = match.group(3)
    sample_no = match.group(4)

    return {
        "case": f"c{case_no}",
        "glass": f"g{glass_no}",
        "liquid": liquid,
        "sample_no": int(sample_no),
        "stem": filepath.stem,
        "filename": filepath.name,
        "path": filepath,
    }


def discover_groups(input_dir):
    """
    Discover all CSV files and group them by case / glass / liquid.
    """
    input_path = Path(input_dir)
    groups = {}

    for csv_file in sorted(input_path.glob("*.csv")):
        meta = parse_file_metadata(csv_file)
        if meta is None:
            continue

        key = (meta["case"], meta["glass"], meta["liquid"])
        groups.setdefault(key, []).append(meta)

    for key in groups:
        groups[key] = sorted(groups[key], key=lambda x: x["sample_no"])

    return groups


# =========================
# HELPER FUNCTIONS
# =========================

def load_csv(filepath):
    """
    Load CSV file and keep relevant columns.
    """
    df = pd.read_csv(filepath)

    required = [TIME_COL] + SENSORS + [CAMERA_COL]
    df = df[required].copy()

    df = df.dropna(subset=[TIME_COL] + SENSORS)
    df = df.sort_values(TIME_COL).reset_index(drop=True)

    return df


def moving_average(signal, window=5):
    """
    Apply simple moving average smoothing to reduce noise.
    """
    return pd.Series(signal).rolling(
        window=window,
        center=True,
        min_periods=1
    ).mean().to_numpy()


def find_pour_start_window(df, sensor_col, change_threshold=10, window_points=5,
                           min_time_ms=500, smooth_window=5):
    """
    Detect pouring start based on cumulative signal change over a short window.
    """
    t = df[TIME_COL].to_numpy()
    x = df[sensor_col].to_numpy()

    x_smooth = moving_average(x, window=smooth_window)

    valid_idx = np.where(t >= (t[0] + min_time_ms))[0]
    if len(valid_idx) == 0:
        return None

    start_idx = valid_idx[0]

    for i in range(start_idx, len(x_smooth) - window_points):
        delta_window = x_smooth[i + window_points] - x_smooth[i]
        if abs(delta_window) > change_threshold:
            return t[i]

    return None


def find_pour_start_window_bad_data(df, min_time_ms=4000):
    """
    Detect pouring start based on a minimum time threshold without windows calculation, because data may be noisy.
    """
    t = df[TIME_COL].to_numpy()

    valid_idx = np.where(t >= (t[0] + min_time_ms))[0]
    if len(valid_idx) == 0:
        return None

    start_idx = valid_idx[0]

    return t[start_idx]

def normalize_time(df, t0):
    """
    Normalize time so that pouring start becomes t = 0.
    """
    out = df.copy()
    out["t_norm"] = out[TIME_COL] - t0
    return out


def interpolate_signal(df, sensor_col, t_grid):
    """
    Interpolate the signal onto a common normalized time grid.
    """
    t = df["t_norm"].to_numpy()
    x = df[sensor_col].to_numpy()

    unique_t, unique_idx = np.unique(t, return_index=True)
    unique_x = x[unique_idx]

    if len(unique_t) < 2:
        return np.full_like(t_grid, np.nan, dtype=float)

    y = np.interp(t_grid, unique_t, unique_x, left=np.nan, right=np.nan)
    y[t_grid < unique_t.min()] = np.nan
    y[t_grid > unique_t.max()] = np.nan

    return y


def compute_metrics(t_grid, y, baseline_window_ms, steady_window_from_end_ms, expected_delta_mm=None):
    """
    Compute basic signal metrics and compare measured signal change
    with the expected liquid height.

    The steady-state interval is defined as the last
    `steady_window_from_end_ms` milliseconds of the valid signal.
    """
    baseline_mask = (t_grid >= -baseline_window_ms) & (t_grid < 0)

    valid_mask = ~np.isnan(y)

    if not np.any(valid_mask):
        return {
            "first_value": np.nan,
            "last_value": np.nan,
            "baseline_mean": np.nan,
            "steady_mean": np.nan,
            "delta_signal": np.nan,
            "measured_delta_mm": np.nan,
            "expected_delta_mm": expected_delta_mm,
            "delta_error_mm": np.nan,
            "abs_delta_error_mm": np.nan,
            "steady_std": np.nan,
        }

    valid_times = t_grid[valid_mask]
    t_end = np.max(valid_times)
    steady_start_time = t_end - steady_window_from_end_ms

    steady_mask = (t_grid >= steady_start_time) & valid_mask

    baseline = np.nanmean(y[baseline_mask]) if np.any(baseline_mask) else np.nan
    steady_mean = np.nanmean(y[steady_mask]) if np.any(steady_mask) else np.nan
    steady_std = np.nanstd(y[steady_mask]) if np.any(steady_mask) else np.nan

    measured_delta = baseline - steady_mean if not (np.isnan(baseline) or np.isnan(steady_mean)) else np.nan

    if expected_delta_mm is None or np.isnan(measured_delta):
        delta_error_mm = np.nan
        abs_delta_error_mm = np.nan
    else:
        delta_error_mm = measured_delta - expected_delta_mm
        abs_delta_error_mm = abs(delta_error_mm)

    return {
        "first_value": baseline,
        "last_value": steady_mean,
        "baseline_mean": baseline,
        "steady_mean": steady_mean,
        "delta_signal": measured_delta,
        "measured_delta_mm": measured_delta,
        "expected_delta_mm": expected_delta_mm,
        "delta_error_mm": delta_error_mm,
        "abs_delta_error_mm": abs_delta_error_mm,
        "steady_std": steady_std,
    }

def compute_camera_detection_coverage(df, t0, inference_time_ms):
    """
    Compute how many valid camera detections were produced
    compared to the theoretically possible number of detections.

    Valid detections are classes 0..4.
    Class 9 ("thinking") is excluded from actual detections.

    Returns:
        dict with:
            duration_ms
            actual_detected
            potential_detected
            detection_ratio
    """
    cam_df = df[[TIME_COL, CAMERA_COL]].copy()
    cam_df["t_norm"] = cam_df[TIME_COL] - t0

    # Use all timestamps after pouring start to estimate total duration
    cam_post = cam_df[cam_df["t_norm"] >= 0].copy()

    if cam_post.empty:
        return {
            "duration_ms": np.nan,
            "actual_detected": 0,
            "potential_detected": np.nan,
            "detection_ratio": np.nan,
        }

    duration_ms = cam_post["t_norm"].max()

    # Actual valid detections = classes 0..4
    actual_detected = int(cam_post[cam_post[CAMERA_COL].isin([0, 1, 2, 3, 4])].shape[0])

    if inference_time_ms <= 0 or pd.isna(duration_ms):
        potential_detected = np.nan
        detection_ratio = np.nan
    else:
        potential_detected = duration_ms / inference_time_ms
        detection_ratio = actual_detected / potential_detected if potential_detected > 0 else np.nan

    return {
        "duration_ms": duration_ms,
        "actual_detected": actual_detected,
        "potential_detected": potential_detected,
        "detection_ratio": detection_ratio,
    }

def compare_signals(x, y):
    """
    Compare two aligned signals using RMSE, MAE, and Pearson correlation.
    """
    mask = ~np.isnan(x) & ~np.isnan(y)
    x_valid = x[mask]
    y_valid = y[mask]

    if len(x_valid) < 2:
        return {
            "n_points": len(x_valid),
            "rmse": np.nan,
            "mae": np.nan,
            "correlation": np.nan,
        }

    rmse = np.sqrt(np.mean((x_valid - y_valid) ** 2))
    mae = np.mean(np.abs(x_valid - y_valid))

    if np.std(x_valid) == 0 or np.std(y_valid) == 0:
        corr = np.nan
    else:
        corr = np.corrcoef(x_valid, y_valid)[0, 1]

    return {
        "n_points": len(x_valid),
        "rmse": rmse,
        "mae": mae,
        "correlation": corr,
    }


def evaluate_camera(df, t0, num_classes=5):
    """
    Evaluate camera predictions using time-based pseudo ground truth.
    """
    if CAMERA_COL not in df.columns:
        return [], None

    cam_df = df[[TIME_COL, CAMERA_COL]].copy()
    cam_df["t_norm"] = cam_df[TIME_COL] - t0

    cam_df = cam_df[(cam_df["t_norm"] >= 0) & (cam_df[CAMERA_COL] != 9)].copy()
    cam_df = cam_df[cam_df[CAMERA_COL].isin([0, 1, 2, 3, 4])].copy()

    if cam_df.empty:
        return [], None

    t = cam_df["t_norm"].to_numpy()
    preds = cam_df[CAMERA_COL].astype(int).to_numpy()

    t_min = np.min(t)
    t_max = np.max(t)

    if t_max <= t_min:
        return [], None

    t_scaled = (t - t_min) / (t_max - t_min)
    gt = np.floor(t_scaled * num_classes).astype(int)
    gt = np.clip(gt, 0, num_classes - 1)

    class_rows = []
    total_correct = 0
    total_count = 0

    for cls in range(num_classes):
        mask = gt == cls
        total = int(np.sum(mask))

        if total == 0:
            correct = 0
            incorrect = 0
            accuracy = np.nan
        else:
            correct = int(np.sum(preds[mask] == cls))
            incorrect = total - correct
            accuracy = correct / total

        class_rows.append({
            "class_id": cls,
            "class_name": CLASS_NAMES.get(cls, str(cls)),
            "total": total,
            "correct": correct,
            "incorrect": incorrect,
            "accuracy": accuracy
        })

        total_correct += correct
        total_count += total

    overall_accuracy = total_correct / total_count if total_count > 0 else np.nan

    overall_row = {
        "class_id": "overall",
        "class_name": "overall",
        "total": total_count,
        "correct": total_correct,
        "incorrect": total_count - total_correct,
        "accuracy": overall_accuracy
    }

    return class_rows, overall_row


# =========================
# PLOTTING
# =========================

def add_bar_labels(ax, bars, fmt="{:.2f}", fontsize=GRAPHS_LABELS_FONT_SIZE, rotation=0):
    """
    Add numeric labels above bars.
    """
    for bar in bars:
        height = bar.get_height()

        if np.isnan(height):
            continue

        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=fontsize,
            rotation=rotation
        )


def plot_camera_accuracy(camera_summary_df, output_dir):
    df = camera_summary_df.copy()
    df = df[df["class_id"].astype(str) != "overall"].copy()
    if df.empty:
        return

    df["accuracy"] = pd.to_numeric(df["accuracy"], errors="coerce")

    plt.figure(figsize=(8, 5))
    bars = plt.bar(df["class_name"], df["accuracy"])
    ax = plt.gca()
    add_bar_labels(ax, bars, fmt="{:.2f}")

    plt.ylabel("Accuracy", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.xlabel("Class", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.title("Camera Classification Accuracy per Class")
    plt.ylim(0, 1.1)
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "camera_accuracy_per_class.png", dpi=300)
    plt.close()


def plot_camera_correct_incorrect(camera_summary_df, output_dir):
    df = camera_summary_df.copy()
    df = df[df["class_id"].astype(str) != "overall"].copy()
    if df.empty:
        return

    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df["incorrect"] = pd.to_numeric(df["incorrect"], errors="coerce")

    x = np.arange(len(df))
    width = 0.35

    plt.figure(figsize=(9, 5))
    bars1 = plt.bar(x - width / 2, df["correct"], width, label="Correct")
    bars2 = plt.bar(x + width / 2, df["incorrect"], width, label="Incorrect")

    ax = plt.gca()
    add_bar_labels(ax, bars1, fmt="{:.0f}")
    add_bar_labels(ax, bars2, fmt="{:.0f}")

    plt.xticks(x, df["class_name"])
    plt.ylabel("Count", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.xlabel("Class", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.title("Correct vs Incorrect Camera Predictions per Class", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "camera_correct_incorrect.png", dpi=300)
    plt.close()


def plot_camera_stacked(camera_summary_df, output_dir):
    df = camera_summary_df.copy()
    df = df[df["class_id"].astype(str) != "overall"].copy()
    if df.empty:
        return

    df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
    df["incorrect"] = pd.to_numeric(df["incorrect"], errors="coerce")

    plt.figure(figsize=(9, 5))
    bars1 = plt.bar(df["class_name"], df["correct"], label="Correct")
    bars2 = plt.bar(df["class_name"], df["incorrect"], bottom=df["correct"], label="Incorrect")

    ax = plt.gca()
    add_bar_labels(ax, bars1, fmt="{:.0f}")

    for bar, correct_value, incorrect_value in zip(bars2, df["correct"], df["incorrect"]):
        total_height = correct_value + incorrect_value
        if np.isnan(total_height):
            continue
        ax.annotate(
            f"{int(total_height)}",
            xy=(bar.get_x() + bar.get_width() / 2, total_height),
            xytext=(0, 3),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=8
        )

    plt.ylabel("Count", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.xlabel("Class", fontsize=GRAPHS_LABELS_FONT_SIZE)
    plt.title("Stacked Correct vs Incorrect Camera Predictions", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.legend()
    plt.grid(axis="y", linestyle="--", alpha=0.7)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "camera_stacked.png", dpi=300)
    plt.close()


def plot_all_sensors_combined(aligned_data, t_grid, output_dir):
    """
    Plot ToF, US, and IR in one row.
    """
    sensors = list(aligned_data.keys())
    fig, axes = plt.subplots(1, len(sensors), figsize=(18, 5), sharex=True)

    if len(sensors) == 1:
        axes = [axes]

    for ax, sensor in zip(axes, sensors):
        sensor_matrix = []

        for name, y in aligned_data[sensor].items():
            ax.plot(t_grid, y, alpha=0.6, label=name)
            sensor_matrix.append(y)

        sensor_matrix = np.array(sensor_matrix, dtype=float)
        mean_curve = np.nanmean(sensor_matrix, axis=0)
        std_curve = np.nanstd(sensor_matrix, axis=0)

        ax.plot(t_grid, mean_curve, linewidth=2.5, label="Mean")
        ax.fill_between(
            t_grid,
            mean_curve - std_curve,
            mean_curve + std_curve,
            alpha=0.2
        )
        ax.axvline(0, linestyle="--", linewidth=1.5, label="Pouring start")

        ax.set_title(sensor, fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Normalized time (ms)", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.grid(True)
        ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

    axes[0].set_ylabel("Distance (mm)", fontsize=GRAPHS_LABELS_FONT_SIZE)
    fig.suptitle("Sensor Comparison (Aligned Measurements)", fontsize=GRAPHS_TITLE_FONT_SIZE)

    plt.tight_layout()
    plt.savefig(Path(output_dir) / "all_sensors_combined.png", dpi=300)
    plt.close()


def plot_all_sensors_combined_2x2(aligned_data, t_grid, output_dir):
    """
    Plot ToF, US, and IR in a 2x2 layout.
    The fourth subplot is intentionally left empty.
    """
    sensor_positions = {
        "ToF(mm)": (0, 0),
        "US(mm)": (0, 1),
        "IR(mm)": (1, 0),
    }

    fig, axes = plt.subplots(2, 2, figsize=(14, 10), sharex=True)
    axes = np.array(axes)

    for sensor, (row, col) in sensor_positions.items():
        ax = axes[row, col]
        sensor_matrix = []

        if sensor not in aligned_data:
            ax.set_title(sensor)
            ax.text(0.5, 0.5, "No data", ha="center", va="center", transform=ax.transAxes)
            continue

        for name, y in aligned_data[sensor].items():
            ax.plot(t_grid, y, alpha=0.6, label=name)
            sensor_matrix.append(y)

        sensor_matrix = np.array(sensor_matrix, dtype=float)

        if sensor_matrix.size > 0:
            mean_curve = np.nanmean(sensor_matrix, axis=0)
            std_curve = np.nanstd(sensor_matrix, axis=0)

            ax.plot(t_grid, mean_curve, linewidth=2.5, label="Mean")
            ax.fill_between(
                t_grid,
                mean_curve - std_curve,
                mean_curve + std_curve,
                alpha=0.2
            )

        ax.axvline(0, linestyle="--", linewidth=1.5, label="Pouring start")
        ax.set_title(sensor, fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Normalized time (ms)", fontsize=GRAPHS_LABELS_FONT_SIZE - 3)
        ax.set_ylabel("Distance (mm)", fontsize=GRAPHS_LABELS_FONT_SIZE - 2)
        ax.grid(True)
        ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

    axes[1, 1].axis("off")

    fig.suptitle("Sensor Comparison (Aligned Measurements)", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.tight_layout()
    plt.savefig(Path(output_dir) / "all_sensors_combined_2x2.png", dpi=300)
    plt.close()


# =========================
# CASE-LEVEL SENSOR SUMMARY PLOTTING
# =========================

def collect_case_level_data(output_root, case_id, sensors):
    case_path = Path(output_root) / case_id

    data = {
        sensor: {
            "hw": {},
            "cof": {}
        } for sensor in sensors
    }

    for glass_id in ["g1", "g2", "g3"]:
        for liquid in ["hw", "cof"]:
            group_dir = case_path / glass_id / liquid

            similarity_file = group_dir / "signal_similarity_summary.csv"
            sensor_file = group_dir / "sensor_summary.csv"

            if not similarity_file.exists() or not sensor_file.exists():
                continue

            similarity_df = pd.read_csv(similarity_file)
            sensor_df = pd.read_csv(sensor_file)

            for sensor in sensors:
                sim_row = similarity_df[similarity_df["sensor"] == sensor]
                sen_row = sensor_df[sensor_df["sensor"] == sensor]

                if sim_row.empty or sen_row.empty:
                    continue

                data[sensor][liquid][glass_id] = {
                    "rmse_mean": pd.to_numeric(sim_row["rmse_mean"], errors="coerce").iloc[0],
                    "correlation_mean": pd.to_numeric(sim_row["correlation_mean"], errors="coerce").iloc[0],
                    "measured_delta_mm_mean": pd.to_numeric(sen_row["measured_delta_mm_mean"], errors="coerce").iloc[0],
                }

    return data


def plot_case_sensor_summary(case_id, sensor_name, sensor_case_data, output_root):
    metrics = ["rmse_mean", "correlation_mean", "measured_delta_mm_mean"]
    titles = ["RMSE Mean", "Correlation Mean", "Measured Delta Mean (mm)"]
    liquids = ["hw", "cof"]
    glasses = ["g1", "g2", "g3"]

    liquids_names = [RENAMED_LIQUID_NAME.get(k, "Unknown") for k in liquids]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    x = np.arange(len(liquids))
    width = 0.22

    for ax, metric, title in zip(axes, metrics, titles):
        all_values = []

        for idx, glass_id in enumerate(glasses):
            values = []
            for liquid in liquids:
                value = np.nan
                if glass_id in sensor_case_data[liquid]:
                    value = sensor_case_data[liquid][glass_id].get(metric, np.nan)
                values.append(value)

            bars = ax.bar(
                x + (idx - 1) * width,
                values,
                width,
                label=RENAMED_GLASS_NAME[glass_id]
            )

            add_bar_labels(ax, bars, fmt="{:.2f}", fontsize=GRAPHS_LABELS_FONT_SIZE)
            all_values.extend([v for v in values if not np.isnan(v)])

        ax.set_xticks(x)
        ax.set_xticklabels(liquids_names, fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_title(title, fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Liquid type", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

        if metric == "correlation_mean":
            ax.set_ylim(0, 1.1)
        else:
            if len(all_values) > 0:
                ymax = max(all_values)
                ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1)

    axes[0].set_ylabel("Value")

    fig.suptitle(f"{RENAMED_CASE_NAME[case_id]} - {sensor_name}", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.tight_layout()

    safe_name_map = {
        "ToF(mm)": "ToF",
        "US(mm)": "US",
        "IR(mm)": "IR",
    }
    output_path = Path(output_root) / case_id / f"{safe_name_map.get(sensor_name, sensor_name)}_data.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_case_sensor_summary_2x2(case_id, sensor_name, sensor_case_data, output_root):
    """
    Create one 2x2 figure for one sensor in one case.
    """
    metrics = ["rmse_mean", "correlation_mean", "measured_delta_mm_mean"]
    titles = ["RMSE Mean", "Correlation Mean", "Measured Delta Mean (mm)"]
    liquids = ["hw", "cof"]
    glasses = ["g1", "g2", "g3"]

    liquids_names = [RENAMED_LIQUID_NAME.get(k, "Unknown") for k in liquids]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = np.array(axes)

    subplot_positions = {
        "rmse_mean": (0, 0),
        "correlation_mean": (0, 1),
        "measured_delta_mm_mean": (1, 0),
    }

    x = np.arange(len(liquids))
    width = 0.22

    for metric, title in zip(metrics, titles):
        row, col = subplot_positions[metric]
        ax = axes[row, col]
        all_values = []

        for idx, glass_id in enumerate(glasses):
            values = []
            for liquid in liquids:
                value = np.nan
                if glass_id in sensor_case_data[liquid]:
                    value = sensor_case_data[liquid][glass_id].get(metric, np.nan)
                values.append(value)

            bars = ax.bar(
                x + (idx - 1) * width,
                values,
                width,
                label=RENAMED_GLASS_NAME[glass_id]
            )

            add_bar_labels(ax, bars, fmt="{:.2f}", fontsize=GRAPHS_LABELS_FONT_SIZE)
            all_values.extend([v for v in values if not np.isnan(v)])

        ax.set_xticks(x)
        ax.set_xticklabels(liquids_names, fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_title(title, fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Liquid type", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_ylabel("Value", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

        if metric == "correlation_mean":
            ax.set_ylim(0, 1.1)
        else:
            if len(all_values) > 0:
                ymax = max(all_values)
                ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1)

    axes[1, 1].axis("off")

    fig.suptitle(f"{RENAMED_CASE_NAME[case_id]} - {sensor_name}", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.tight_layout()

    safe_name_map = {
        "ToF(mm)": "ToF",
        "US(mm)": "US",
        "IR(mm)": "IR",
    }
    output_path = Path(output_root) / case_id / f"{safe_name_map.get(sensor_name, sensor_name)}_data_2x2.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_case_summary_plots(output_root, sensors):
    output_root = Path(output_root)

    if not output_root.exists():
        return

    case_dirs = [p for p in output_root.iterdir() if p.is_dir() and re.fullmatch(r"c\d+", p.name)]

    for case_dir in sorted(case_dirs):
        case_id = case_dir.name
        case_data = collect_case_level_data(output_root, case_id, sensors)

        for sensor in sensors:
            plot_case_sensor_summary(case_id, sensor, case_data[sensor], output_root)


def create_case_summary_plots_2x2(output_root, sensors):
    """
    Create case-level 2x2 sensor summary plots for each case.
    """
    output_root = Path(output_root)

    if not output_root.exists():
        return

    case_dirs = [p for p in output_root.iterdir() if p.is_dir() and re.fullmatch(r"c\d+", p.name)]

    for case_dir in sorted(case_dirs):
        case_id = case_dir.name
        case_data = collect_case_level_data(output_root, case_id, sensors)

        for sensor in sensors:
            plot_case_sensor_summary_2x2(case_id, sensor, case_data[sensor], output_root)


def plot_big_case_sensor_summary(case_id, case_data, output_root):
    sensors = ["ToF(mm)", "US(mm)", "IR(mm)"]
    sensor_titles = {
        "ToF(mm)": "ToF",
        "US(mm)": "US",
        "IR(mm)": "IR",
    }

    metrics = ["rmse_mean", "correlation_mean", "measured_delta_mm_mean"]
    metric_titles = ["RMSE Mean", "Correlation Mean", "Measured Delta Mean (mm)"]

    liquids = ["hw", "cof"]
    glasses = ["g1", "g2", "g3"]

    liquids_names = [RENAMED_LIQUID_NAME.get(k, "Unknown") for k in liquids]

    fig, axes = plt.subplots(3, 3, figsize=(18, 14))

    x = np.arange(len(liquids))
    width = 0.22

    for row_idx, sensor in enumerate(sensors):
        for col_idx, (metric, metric_title) in enumerate(zip(metrics, metric_titles)):
            ax = axes[row_idx, col_idx]
            all_values = []

            sensor_case_data = case_data[sensor]

            for idx, glass_id in enumerate(glasses):
                values = []
                for liquid in liquids:
                    value = np.nan
                    if glass_id in sensor_case_data[liquid]:
                        value = sensor_case_data[liquid][glass_id].get(metric, np.nan)
                    values.append(value)

                bars = ax.bar(
                    x + (idx - 1) * width,
                    values,
                    width,
                    label=RENAMED_GLASS_NAME[glass_id]
                )

                add_bar_labels(ax, bars, fmt="{:.2f}", fontsize=GRAPHS_LABELS_FONT_SIZE)
                all_values.extend([v for v in values if not np.isnan(v)])

            ax.set_xticks(x)
            ax.set_xticklabels(liquids_names, fontsize=GRAPHS_LABELS_FONT_SIZE)
            ax.grid(axis="y", linestyle="--", alpha=0.7)

            if row_idx == 0:
                ax.set_title(metric_title)

            if col_idx == 0:
                ax.set_ylabel(sensor_titles[sensor], fontsize=GRAPHS_LABELS_FONT_SIZE)

            if row_idx == 2:
                ax.set_xlabel("Liquid type", fontsize=GRAPHS_LABELS_FONT_SIZE)

            if metric == "correlation_mean":
                ax.set_ylim(0, 1.1)
            else:
                if len(all_values) > 0:
                    ymax = max(all_values)
                    ax.set_ylim(0, ymax * 1.18 if ymax > 0 else 1)

            if row_idx == 0 and col_idx == 2:
                ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

    fig.suptitle(f"{RENAMED_CASE_NAME[case_id]} - Combined Sensor Summary", fontsize=GRAPHS_TITLE_FONT_SIZE)
    plt.tight_layout()

    output_path = Path(output_root) / case_id / "all_sensors_case_summary.png"
    plt.savefig(output_path, dpi=300)
    plt.close()


def create_big_case_sensor_plots(output_root, sensors):
    output_root = Path(output_root)

    if not output_root.exists():
        return

    case_dirs = [p for p in output_root.iterdir() if p.is_dir() and re.fullmatch(r"c\d+", p.name)]

    for case_dir in sorted(case_dirs):
        case_id = case_dir.name
        case_data = collect_case_level_data(output_root, case_id, sensors)
        plot_big_case_sensor_summary(case_id, case_data, output_root)


# =========================
# CASE-LEVEL CAMERA PLOTTING
# =========================

def collect_case_camera_data(output_root, case_id):
    """
    Collect camera correct/incorrect counts for each glass and liquid type
    from camera_evaluation_summary.csv files, and detection ratio data
    from camera_detection_coverage_summary.csv files.

    Returns:
        {
            "hw": {
                "g1": {
                    "class_df": ...,
                    "coverage_ratio": ...
                },
                ...
            },
            "cof": {
                ...
            }
        }
    """
    case_path = Path(output_root) / case_id

    data = {
        "hw": {},
        "cof": {}
    }

    for glass_id in ["g1", "g2", "g3"]:
        for liquid in ["hw", "cof"]:
            summary_file = case_path / glass_id / liquid / "camera_evaluation_summary.csv"
            coverage_file = case_path / glass_id / liquid / "camera_detection_coverage_summary.csv"

            class_df = None
            coverage_ratio = np.nan
            potential_detected = np.nan

            if summary_file.exists():
                df = pd.read_csv(summary_file)

                if not df.empty:
                    df = df[df["class_id"].astype(str) != "overall"].copy()

                    if not df.empty:
                        df["class_id"] = pd.to_numeric(df["class_id"], errors="coerce")
                        df["correct"] = pd.to_numeric(df["correct"], errors="coerce")
                        df["incorrect"] = pd.to_numeric(df["incorrect"], errors="coerce")
                        df = df.sort_values("class_id").reset_index(drop=True)
                        class_df = df

            if coverage_file.exists():
                coverage_df = pd.read_csv(coverage_file)
                if not coverage_df.empty and "detection_ratio" in coverage_df.columns:
                    coverage_ratio = pd.to_numeric(
                        coverage_df["detection_ratio"], errors="coerce"
                    ).iloc[0]

                    if "total_potential_detected" in coverage_df.columns:
                        potential_detected = pd.to_numeric(
                            coverage_df["total_potential_detected"], errors="coerce"
                        ).iloc[0]

            data[liquid][glass_id] = {
                "class_df": class_df,
                "coverage_ratio": coverage_ratio,
                "potential_detected": potential_detected
            }

    return data

def add_stacked_bar_labels(ax, bars, bottoms=None, fmt="{:.0f}", fontsize=GRAPHS_LABELS_FONT_SIZE, min_value=1e-9):
    """
    Add labels centered inside stacked bar segments.
    """
    if bottoms is None:
        bottoms = np.zeros(len(bars))

    for bar, bottom in zip(bars, bottoms):
        height = bar.get_height()

        if np.isnan(height) or height <= min_value:
            continue

        ax.annotate(
            fmt.format(height),
            xy=(bar.get_x() + bar.get_width() / 2, bottom + height / 2),
            ha="center",
            va="center",
            fontsize=fontsize,
            color="black"
        )

def plot_case_camera_correct_incorrect_2x2(case_id, liquid, case_camera_data, output_root):
    """
    Create one 2x2 camera plot for a single liquid type (hw or cof):

        top-left:  g1 correct vs incorrect by class
        top-right: g2 correct vs incorrect by class
        bottom-left: g3 correct vs incorrect by class
        bottom-right: detection ratio by glass (g1, g2, g3)

    Output:
        results/cX/camera_hw_correct_incorrect_2x2.png
        results/cX/camera_cof_correct_incorrect_2x2.png
    """
    liquid_titles = {
        "hw": "Hot Water",
        "cof": "Coffee"
    }
    glasses = ["g1", "g2", "g3"]

    fig, axes = plt.subplots(2, 2, figsize=(16, 10))

    class_order = [0, 1, 2, 3, 4]
    class_labels = [CLASS_NAMES[c] for c in class_order]

    x = np.arange(len(class_order))

    # -------------------------
    # First 3 subplots: one glass per subplot
    # -------------------------
    subplot_positions = [(0, 0), (0, 1), (1, 0)]
    width = 0.35

    for glass_id, (r, c) in zip(glasses, subplot_positions):
        ax = axes[r, c]

        entry = case_camera_data[liquid].get(glass_id, {})
        df = entry.get("class_df", None)

        if df is not None:
            correct_values = []
            incorrect_values = []

            for cls in class_order:
                row = df[df["class_id"] == cls]
                if row.empty:
                    correct_values.append(0)
                    incorrect_values.append(0)
                else:
                    correct_values.append(float(row["correct"].iloc[0]))
                    incorrect_values.append(float(row["incorrect"].iloc[0]))
        else:
            correct_values = [0] * len(class_order)
            incorrect_values = [0] * len(class_order)

        potential_total = entry.get("potential_detected", np.nan)

        if np.isnan(potential_total):
            potential_per_class = np.nan
            remaining_values = [np.nan] * len(class_order)
        else:
            potential_per_class = potential_total / len(class_order)
            remaining_values = []

            for correct, incorrect in zip(correct_values, incorrect_values):
                remaining = potential_per_class - correct - incorrect
                remaining_values.append(max(0, remaining))

        bars_correct = ax.bar(
            x,
            correct_values,
            width,
            label="Correct",
            color="green"
        )

        bars_incorrect = ax.bar(
            x,
            incorrect_values,
            width,
            bottom=correct_values,
            label="Incorrect",
            color="red"
        )

        bars_remaining = ax.bar(
            x,
            remaining_values,
            width,
            bottom=np.array(correct_values) + np.array(incorrect_values),
            label="Theoretical remaining",
            color="blue"
        )

        add_stacked_bar_labels(ax, bars_correct, bottoms=np.zeros(len(correct_values)))
        add_stacked_bar_labels(ax, bars_incorrect, bottoms=np.array(correct_values))
        add_stacked_bar_labels(
            ax,
            bars_remaining,
            bottoms=np.array(correct_values) + np.array(incorrect_values),
            min_value=0.5
        )

        totals = (
            np.array(correct_values, dtype=float)
            + np.array(incorrect_values, dtype=float)
            + np.array(remaining_values, dtype=float)
        )

        valid_totals = totals[~np.isnan(totals)]

        if len(valid_totals) > 0:
            ax.set_ylim(0, max(valid_totals) * 1.15)

        ax.set_xticks(x)
        ax.set_xticklabels(class_labels, rotation=0, fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_title(f"{RENAMED_LIQUID_NAME[liquid]} - {RENAMED_GLASS_NAME[glass_id]}", fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Class", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_ylabel("Count", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.grid(axis="y", linestyle="--", alpha=0.7)
        if case_id == "c2" and liquid == "hw" and glass_id == "g3":
            # Special case for this specific plot to avoid legend overlap the bar value
            ax.legend(loc="best", fontsize=GRAPHS_LEGEND_FONT_SIZE - 1)
        else:
            ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

    axes[1, 1].axis("off")

    fig.suptitle(f"{RENAMED_CASE_NAME[case_id]} - {liquid_titles[liquid]} Camera Summary", fontsize=GRAPHS_TITLE_FONT_SIZE)

    plt.tight_layout()

    safe_name = {
        "hw": "camera_hw_correct_incorrect_2x2.png",
        "cof": "camera_cof_correct_incorrect_2x2.png"
    }

    output_path = Path(output_root) / case_id / safe_name[liquid]
    plt.savefig(output_path, dpi=300)
    plt.close()

def plot_case_camera_detection_ratio_combined(case_id, case_camera_data, output_root):
    """
    Create one combined detection ratio plot:
        left: hot water
        right: coffee

    Each subplot contains 3 bars:
        g1, g2, g3
    """
    liquids = ["hw", "cof"]
    glasses = ["g1", "g2", "g3"]
    glass_labels = ["Glass 1", "Glass 2", "Glass 3"]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), sharey=True)

    for ax, liquid in zip(axes, liquids):
        ratio_values = []

        for glass_id in glasses:
            entry = case_camera_data[liquid].get(glass_id, {})
            ratio = entry.get("coverage_ratio", np.nan)
            ratio_values.append(ratio)

        x = np.arange(len(glasses))
        bars = ax.bar(x, ratio_values)

        add_bar_labels(ax, bars, fmt="{:.2f}", fontsize=GRAPHS_LABELS_FONT_SIZE)

        ax.set_xticks(x)
        ax.set_xticklabels(glass_labels, fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_title(f"{RENAMED_LIQUID_NAME[liquid]} Detection Ratio", fontsize=GRAPHS_TITLE_FONT_SIZE)
        ax.set_xlabel("Glass", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.set_ylabel("Detected / Potential", fontsize=GRAPHS_LABELS_FONT_SIZE)
        ax.grid(axis="y", linestyle="--", alpha=0.7)

        valid_values = [v for v in ratio_values if not np.isnan(v)]
        if len(valid_values) > 0:
            ymax = max(valid_values)
            ax.set_ylim(0, max(1.1, ymax * 1.2))
        else:
            ax.set_ylim(0, 1.1)

        ax.axhline(1.0, linestyle="--", linewidth=1, label="Theoretical maximum")
        ax.legend(fontsize=GRAPHS_LEGEND_FONT_SIZE)

    fig.suptitle(f"{RENAMED_CASE_NAME[case_id]} - Camera Detection Ratio", fontsize=GRAPHS_TITLE_FONT_SIZE)

    plt.tight_layout()

    output_path = Path(output_root) / case_id / "camera_detection_ratio_combined.png"
    plt.savefig(output_path, dpi=300)
    plt.close()

def create_case_camera_plots(output_root):
    """
    Create two separate 2x2 camera plots for each case:
        - one for hot water
        - one for coffee
    """
    output_root = Path(output_root)

    if not output_root.exists():
        return

    case_dirs = [p for p in output_root.iterdir() if p.is_dir() and re.fullmatch(r"c\d+", p.name)]

    for case_dir in sorted(case_dirs):
        case_id = case_dir.name
        case_camera_data = collect_case_camera_data(output_root, case_id)

        plot_case_camera_correct_incorrect_2x2(case_id, "hw", case_camera_data, output_root)
        plot_case_camera_correct_incorrect_2x2(case_id, "cof", case_camera_data, output_root)
        plot_case_camera_detection_ratio_combined(case_id, case_camera_data, output_root)

# =========================
# ANALYSIS FOR ONE GROUP
# =========================

def analyze_group(file_infos, output_dir, liquid_type, glass_id):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    params = ANALYSIS_PARAMS[liquid_type]

    window_points = params["window_points"]
    min_time_after_start_ms = params["min_time_after_start_ms"]
    resample_step_ms = params["resample_step_ms"]
    baseline_window_ms = params["baseline_window_ms"]
    steady_window_from_end_ms = params["steady_window_from_end_ms"]
    max_analysis_time_ms = params["max_analysis_time_ms"]
    smooth_window = params["smooth_window"]

    datasets = {}
    trial_t0_map = {}
    start_times = []

    for info in file_infos:
        df = load_csv(info["path"])
        datasets[info["stem"]] = df

    t_grid = np.arange(
        -baseline_window_ms,
        max_analysis_time_ms + resample_step_ms,
        resample_step_ms
    )

    aligned_data = {sensor: {} for sensor in SENSORS}

    for trial_name, df in datasets.items():
        t0_candidates = []

        for sensor in SENSORS:
            t0_sensor = None
            if trial_name == "110426_21-20-25_espdata_c2_g1_hw3" or trial_name == "110426_22-16-23_espdata_c3_g1_hw3":
                """ 
                    This trial has a very noisy ToF signal with multiple fluctuations at the start, making it hard to detect the pouring start reliably. 
                    To avoid an incorrect t0 detection that would misalign the rest of the signal, just minimum time ms would be used for this case instead.
                """
                t0_sensor = find_pour_start_window_bad_data(
                    df,
                    min_time_ms=4000,
                )
            else:
                t0_sensor = find_pour_start_window(
                    df,
                    sensor_col=sensor,
                    change_threshold=THRESHOLDS[sensor],
                    window_points=window_points,
                    min_time_ms=min_time_after_start_ms,
                    smooth_window=smooth_window
                )
            if t0_sensor is not None:
                t0_candidates.append(t0_sensor)

        if len(t0_candidates) == 0:
            t0 = df[TIME_COL].iloc[0]
        else:
            t0 = np.median(t0_candidates)

        trial_t0_map[trial_name] = t0
        start_times.append({"trial": trial_name, "t0_ms": t0})

        df_norm = normalize_time(df, t0)
        for sensor in SENSORS:
            aligned_data[sensor][trial_name] = interpolate_signal(df_norm, sensor, t_grid)

    pd.DataFrame(start_times).to_csv(output_dir / "detected_start_times.csv", index=False)

    expected_for_glass = EXPECTED_FILL_HEIGHTS.get(glass_id, {})

    metrics_rows = []
    for sensor in SENSORS:
        expected_delta_mm = expected_for_glass.get(sensor, np.nan)

        for trial_name, y in aligned_data[sensor].items():

            if DEBUG_CURRENT_TRIAL:
                print(f"Computing metrics for trial '{trial_name}', sensor '{sensor}'")

            m = compute_metrics(
                t_grid,
                y,
                baseline_window_ms=baseline_window_ms,
                steady_window_from_end_ms=steady_window_from_end_ms,
                expected_delta_mm=expected_delta_mm
            )

            metrics_rows.append({
                "trial": trial_name,
                "sensor": sensor,
                "first_value": m["first_value"],
                "last_value": m["last_value"],
                "baseline_mean": m["baseline_mean"],
                "steady_mean": m["steady_mean"],
                "delta_signal": m["delta_signal"],
                "measured_delta_mm": m["measured_delta_mm"],
                "expected_delta_mm": m["expected_delta_mm"],
                "delta_error_mm": m["delta_error_mm"],
                "abs_delta_error_mm": m["abs_delta_error_mm"],
                "steady_std": m["steady_std"],
            })

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(output_dir / "per_trial_metrics.csv", index=False)

    summary = metrics_df.groupby("sensor").agg({
        "first_value": ["mean", "std"],
        "last_value": ["mean", "std"],
        "baseline_mean": ["mean", "std"],
        "steady_mean": ["mean", "std"],
        "delta_signal": ["mean", "std"],
        "measured_delta_mm": ["mean", "std"],
        "expected_delta_mm": ["mean"],
        "delta_error_mm": ["mean", "std"],
        "abs_delta_error_mm": ["mean", "std"],
        "steady_std": ["mean", "std"],
    })
    summary.columns = ["_".join(col).strip() for col in summary.columns.values]
    summary.reset_index().to_csv(output_dir / "sensor_summary.csv", index=False)

    similarity_rows = []
    for sensor in SENSORS:
        trials = list(aligned_data[sensor].keys())
        for i in range(len(trials)):
            for j in range(i + 1, len(trials)):
                trial_1 = trials[i]
                trial_2 = trials[j]
                cmp = compare_signals(aligned_data[sensor][trial_1], aligned_data[sensor][trial_2])

                similarity_rows.append({
                    "sensor": sensor,
                    "trial_1": trial_1,
                    "trial_2": trial_2,
                    "n_points": cmp["n_points"],
                    "rmse": cmp["rmse"],
                    "mae": cmp["mae"],
                    "correlation": cmp["correlation"],
                })

    similarity_df = pd.DataFrame(similarity_rows)
    similarity_df.to_csv(output_dir / "signal_similarity.csv", index=False)

    if not similarity_df.empty:
        similarity_summary = similarity_df.groupby("sensor").agg({
            "rmse": ["mean", "std"],
            "mae": ["mean", "std"],
            "correlation": ["mean", "std"],
            "n_points": ["mean"],
        })
        similarity_summary.columns = [
            "_".join(col).strip() for col in similarity_summary.columns.values
        ]
        similarity_summary.reset_index().to_csv(output_dir / "signal_similarity_summary.csv", index=False)
    else:
        pd.DataFrame(columns=[
            "sensor", "rmse_mean", "rmse_std", "mae_mean", "mae_std",
            "correlation_mean", "correlation_std", "n_points_mean"
        ]).to_csv(output_dir / "signal_similarity_summary.csv", index=False)

    camera_rows = []
    for trial_name, df in datasets.items():
        t0 = trial_t0_map[trial_name]
        class_rows, overall_row = evaluate_camera(df, t0, num_classes=5)

        for row in class_rows:
            camera_rows.append({"trial": trial_name, **row})
        if overall_row is not None:
            camera_rows.append({"trial": trial_name, **overall_row})

    camera_df = pd.DataFrame(camera_rows)
    camera_df.to_csv(output_dir / "camera_evaluation_per_trial.csv", index=False)

    if not camera_df.empty:
        class_only_df = camera_df[camera_df["class_id"].astype(str) != "overall"].copy()

        if not class_only_df.empty:
            camera_summary = class_only_df.groupby(["class_id", "class_name"]).agg({
                "total": "sum",
                "correct": "sum",
                "incorrect": "sum"
            }).reset_index()

            camera_summary["accuracy"] = camera_summary["correct"] / camera_summary["total"]

            overall_total = camera_summary["total"].sum()
            overall_correct = camera_summary["correct"].sum()
            overall_incorrect = camera_summary["incorrect"].sum()
            overall_accuracy = overall_correct / overall_total if overall_total > 0 else np.nan

            overall_summary_row = pd.DataFrame([{
                "class_id": "overall",
                "class_name": "overall",
                "total": overall_total,
                "correct": overall_correct,
                "incorrect": overall_incorrect,
                "accuracy": overall_accuracy
            }])

            camera_summary = pd.concat([camera_summary, overall_summary_row], ignore_index=True)
        else:
            camera_summary = pd.DataFrame(columns=[
                "class_id", "class_name", "total", "correct", "incorrect", "accuracy"
            ])
    else:
        camera_summary = pd.DataFrame(columns=[
            "class_id", "class_name", "total", "correct", "incorrect", "accuracy"
        ])

    camera_summary.to_csv(output_dir / "camera_evaluation_summary.csv", index=False)

    # Camera detection coverage
    coverage_rows = []

    for trial_name, df in datasets.items():
        t0 = trial_t0_map[trial_name]

        coverage = compute_camera_detection_coverage(
            df,
            t0=t0,
            inference_time_ms=MODEL_INFERENCE_TIME_MS
        )

        coverage_rows.append({
            "trial": trial_name,
            "duration_ms": coverage["duration_ms"],
            "actual_detected": coverage["actual_detected"],
            "potential_detected": coverage["potential_detected"],
            "detection_ratio": coverage["detection_ratio"],
        })

    coverage_df = pd.DataFrame(coverage_rows)
    coverage_df.to_csv(output_dir / "camera_detection_coverage_per_trial.csv", index=False)

    if not coverage_df.empty:
        total_duration_ms = pd.to_numeric(coverage_df["duration_ms"], errors="coerce").sum()
        total_actual_detected = pd.to_numeric(coverage_df["actual_detected"], errors="coerce").sum()
        total_potential_detected = pd.to_numeric(coverage_df["potential_detected"], errors="coerce").sum()

        total_detection_ratio = (
            total_actual_detected / total_potential_detected
            if total_potential_detected > 0 else np.nan
        )

        coverage_summary_df = pd.DataFrame([{
            "total_duration_ms": total_duration_ms,
            "total_actual_detected": total_actual_detected,
            "total_potential_detected": total_potential_detected,
            "detection_ratio": total_detection_ratio,
            "inference_time_ms": MODEL_INFERENCE_TIME_MS,
        }])
    else:
        coverage_summary_df = pd.DataFrame([{
            "total_duration_ms": np.nan,
            "total_actual_detected": np.nan,
            "total_potential_detected": np.nan,
            "detection_ratio": np.nan,
            "inference_time_ms": MODEL_INFERENCE_TIME_MS,
        }])

    coverage_summary_df.to_csv(output_dir / "camera_detection_coverage_summary.csv", index=False)

    if SAVE_CAMERA_PLOTS and not camera_summary.empty:
        plot_camera_accuracy(camera_summary, output_dir)
        plot_camera_correct_incorrect(camera_summary, output_dir)
        plot_camera_stacked(camera_summary, output_dir)

    if SAVE_COMBINED_SENSOR_PLOT:
        plot_all_sensors_combined(aligned_data, t_grid, output_dir)

    if SAVE_COMBINED_SENSOR_PLOT_2X2:
        plot_all_sensors_combined_2x2(aligned_data, t_grid, output_dir)


# =========================
# MAIN
# =========================

def main():
    groups = discover_groups(INPUT_DIR)
    Path(OUTPUT_DIR).mkdir(parents=True, exist_ok=True)

    for (case_id, glass_id, liquid), file_infos in groups.items():
        group_output_dir = Path(OUTPUT_DIR) / case_id / glass_id / liquid
        analyze_group(file_infos, group_output_dir, liquid, glass_id)

    if SAVE_CASE_SUMMARY_PLOTS:
        create_case_summary_plots(OUTPUT_DIR, SENSORS)

    if SAVE_CASE_SUMMARY_PLOTS_2X2:
        create_case_summary_plots_2x2(OUTPUT_DIR, SENSORS)

    if SAVE_BIG_CASE_SENSOR_PLOT:
        create_big_case_sensor_plots(OUTPUT_DIR, SENSORS)

    create_case_camera_plots(OUTPUT_DIR)


if __name__ == "__main__":
    main()