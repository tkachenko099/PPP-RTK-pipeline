from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer
from pyproj import Geod

# ============================================================
# 1. PATHS
# ============================================================

RTKLIB_BIN = "rnx2rtkp"

WORKDIR = Path(__file__).resolve().parents[1]
DATA_DIR = WORKDIR / "data"
CONFIG_DIR = WORKDIR / "configs"
RESULTS_DIR = WORKDIR / "results"

RAW_POS_DIR = RESULTS_DIR / "raw_pos"
CSV_DIR = RESULTSS_DIR = RESULTS_DIR / "csv"
FIG_DIR = RESULTS_DIR / "figures"

RAW_POS_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. USER INPUTS
# ============================================================

ROVER_STATION = "THU200GRL"
BASE_STATION = "RESO00CAN"


# Точные координаты rover-станции
REF_LAT = 76.537
REF_LON = -68.825
REF_HEIGHT = 36.2

BASE_LAT = 74.691
BASE_LON = -94.894

ROVER_OBS = DATA_DIR / "obs" / "thu23060.23o"
BASE_OBS = DATA_DIR / "obs" / "reso3060.23o"
NAV_FILE = DATA_DIR / "nav" / "brdc3060.23n"

SP3_FILE = DATA_DIR / "products" / "IGS0DEMFIN_20233060000_01D_05M_ORB.SP3"
CLK_FILE = DATA_DIR / "products" / "IGS0DEMFIN_20233060000_01D_30S_CLK.CLK"

PPP_CONF = CONFIG_DIR / "ppp.conf"
RTK_CONF = CONFIG_DIR / "rtk.conf"

PPP_POS = RAW_POS_DIR / "ppp_rover.pos"
RTK_POS = RAW_POS_DIR / "rtk_rover_base.pos"


# ============================================================
# CALCULATING 2D BASELINE LENGTH
# ============================================================
def baseline_length_km(
    rover_lat, rover_lon,
    base_lat, base_lon
):
    geod = Geod(ellps="WGS84")

    az12, az21, distance_m = geod.inv(
        base_lon, base_lat,
        rover_lon, rover_lat
    )

    return distance_m / 1000


baseline_km = baseline_length_km(
    rover_lat=69.5400,
    rover_lon=-93.5500,
    base_lat=69.1100,
    base_lon=-94.0500
)

print(f"Baseline length: {baseline_km:.2f} km")

BASELINE_KM = baseline_length_km(
    rover_lat=REF_LAT,
    rover_lon=REF_LON,
    base_lat=BASE_LAT,
    base_lon=BASE_LON
)

# ============================================================
# 3. RUN RTKLIB
# ============================================================

def run_ppp():
    cmd = [
        RTKLIB_BIN,
        "-k", str(PPP_CONF),
        str(ROVER_OBS),
        str(NAV_FILE),
        str(SP3_FILE),
        str(CLK_FILE)
    ]

    with PPP_POS.open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, check=True)


def run_rtk():
    cmd = [
        RTKLIB_BIN,
        "-k", str(RTK_CONF),
        str(ROVER_OBS),
        str(BASE_OBS),
        str(NAV_FILE)
    ]

    with RTK_POS.open("w") as f:
        subprocess.run(cmd, stdout=f, stderr=subprocess.PIPE, text=True, check=True)


# ============================================================
# 4. READ RTKLIB .POS
# ============================================================

def read_pos_file(pos_file: Path) -> pd.DataFrame:
    rows = []

    with pos_file.open("r") as f:
        for line in f:
            if line.startswith("%") or not line.strip():
                continue

            parts = line.split()

            try:
                gps_week = int(parts[0])
                tow = float(parts[1])
                lat = float(parts[2])
                lon = float(parts[3])
                height = float(parts[4])
                q = int(parts[5])
                ns = int(parts[6])

                rows.append({
                    "gps_week": gps_week,
                    "tow": tow,
                    "lat": lat,
                    "lon": lon,
                    "height": height,
                    "Q": q,
                    "ns": ns
                })

            except Exception:
                continue

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(f"No valid solution rows found in {pos_file}")

    df["time_seconds"] = df["tow"] - df["tow"].iloc[0]

    return df


# ============================================================
# 5. COORDINATE ERRORS
# ============================================================

transformer_llh_to_ecef = Transformer.from_crs(
    "EPSG:4979",
    "EPSG:4978",
    always_xy=True
)


def llh_to_ecef(lat, lon, h):
    x, y, z = transformer_llh_to_ecef.transform(lon, lat, h)
    return np.array([x, y, z])


def enu_error(lat_ref, lon_ref, h_ref, lat, lon, h):
    ref_ecef = llh_to_ecef(lat_ref, lon_ref, h_ref)
    obs_ecef = llh_to_ecef(lat, lon, h)

    dxyz = obs_ecef - ref_ecef

    lat0 = np.deg2rad(lat_ref)
    lon0 = np.deg2rad(lon_ref)

    rot = np.array([
        [-np.sin(lon0),               np.cos(lon0),                0],
        [-np.sin(lat0)*np.cos(lon0), -np.sin(lat0)*np.sin(lon0),  np.cos(lat0)],
        [ np.cos(lat0)*np.cos(lon0),  np.cos(lat0)*np.sin(lon0),  np.sin(lat0)]
    ])

    east, north, up = rot @ dxyz

    return east, north, up


def add_position_errors(df: pd.DataFrame) -> pd.DataFrame:
    records = []

    for _, row in df.iterrows():
        east, north, up = enu_error(
            REF_LAT,
            REF_LON,
            REF_HEIGHT,
            row["lat"],
            row["lon"],
            row["height"]
        )

        horizontal = np.sqrt(east**2 + north**2)

        records.append({
            "east_error_m": east,
            "north_error_m": north,
            "vertical_error_m": up,
            "horizontal_error_m": horizontal
        })

    err_df = pd.DataFrame(records)

    return pd.concat(
        [df.reset_index(drop=True), err_df.reset_index(drop=True)],
        axis=1
    )


# ============================================================
# 6. METRICS
# ============================================================

def solution_type(q: int) -> str:
    if q == 1:
        return "FIX"
    if q == 2:
        return "FLOAT"
    if q == 5:
        return "SINGLE"
    return "OTHER"


def compute_ppp_metrics(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([{
        "mode": "PPP",
        "station": ROVER_STATION,
        "total_epochs": len(df),
        "horizontal_rms_m": np.sqrt(np.mean(df["horizontal_error_m"] ** 2)),
        "vertical_rms_m": np.sqrt(np.mean(df["vertical_error_m"] ** 2)),
        "mean_horizontal_error_m": df["horizontal_error_m"].mean(),
        "mean_vertical_error_m": df["vertical_error_m"].mean(),
        "median_horizontal_error_m": df["horizontal_error_m"].median(),
        "median_vertical_error_m": df["vertical_error_m"].median(),
        "p95_horizontal_error_m": df["horizontal_error_m"].quantile(0.95),
        "p95_vertical_error_m": df["vertical_error_m"].abs().quantile(0.95)
    }])


def compute_rtk_metrics(df: pd.DataFrame) -> pd.DataFrame:
    total = len(df)

    fixed = int((df["Q"] == 1).sum())
    floating = int((df["Q"] == 2).sum())
    single = int((df["Q"] == 5).sum())

    return pd.DataFrame([{
        "mode": "RTK",
        "rover_station": ROVER_STATION,
        "base_station": BASE_STATION,
        "baseline_km": BASELINE_KM,
        "total_epochs": total,
        "horizontal_rms_m": np.sqrt(np.mean(df["horizontal_error_m"] ** 2)),
        "vertical_rms_m": np.sqrt(np.mean(df["vertical_error_m"] ** 2)),
        "mean_horizontal_error_m": df["horizontal_error_m"].mean(),
        "mean_vertical_error_m": df["vertical_error_m"].mean(),
        "median_horizontal_error_m": df["horizontal_error_m"].median(),
        "median_vertical_error_m": df["vertical_error_m"].median(),
        "p95_horizontal_error_m": df["horizontal_error_m"].quantile(0.95),
        "p95_vertical_error_m": df["vertical_error_m"].abs().quantile(0.95),
        "fixed_epochs": fixed,
        "float_epochs": floating,
        "single_epochs": single,
        "fixing_rate": fixed / total if total > 0 else np.nan,
        "float_rate": floating / total if total > 0 else np.nan,
        "single_rate": single / total if total > 0 else np.nan
    }])


# ============================================================
# 7. ROLLING 5-MINUTE AVERAGE
# ============================================================

def add_rolling_mean_by_time(
    df: pd.DataFrame,
    columns: list[str],
    window_seconds: int = 300
) -> pd.DataFrame:
    """
    Добавляет плавающее среднее в окне 5 минут.

    Важно:
    используется именно временное окно, а не фиксированное число эпох.
    Поэтому метод работает и для 1 Hz, и для 30 s данных.
    """

    df = df.copy()

    time_index = pd.to_timedelta(df["time_seconds"], unit="s")
    tmp = df.set_index(time_index)

    for col in columns:
        df[f"{col}_roll_5min"] = (
            tmp[col]
            .rolling(f"{window_seconds}s", min_periods=1)
            .mean()
            .to_numpy()
        )

    return df


def add_rolling_rms_by_time(
    df: pd.DataFrame,
    columns: list[str],
    window_seconds: int = 300
) -> pd.DataFrame:
    """Добавляет rolling RMS в окне 5 минут.
    """

    df = df.copy()

    time_index = pd.to_timedelta(df["time_seconds"], unit="s")
    tmp = df.set_index(time_index)

    for col in columns:
        df[f"{col}_rms_5min"] = np.sqrt(
            tmp[col]
            .pow(2)
            .rolling(f"{window_seconds}s", min_periods=1)
            .mean()
        ).to_numpy()

    return df


# ============================================================
# 8. PLOTS
# ============================================================

def plot_error_timeseries(df: pd.DataFrame, output_path: Path, title: str):
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["time_seconds"] / 3600,
        df["horizontal_error_m"],
        linewidth=0.7,
        label="Horizontal error"
    )

    plt.plot(
        df["time_seconds"] / 3600,
        df["vertical_error_m"],
        linewidth=0.7,
        label="Vertical error"
    )

    plt.plot(
        df["time_seconds"] / 3600,
        df["horizontal_error_m_roll_5min"],
        linewidth=2.0,
        alpha=0.45,
        label="Horizontal error, 5-min rolling mean"
    )

    plt.plot(
        df["time_seconds"] / 3600,
        df["vertical_error_m_roll_5min"],
        linewidth=2.0,
        alpha=0.45,
        label="Vertical error, 5-min rolling mean"
    )

    plt.xlabel("Time from start, hours")
    plt.ylabel("Error, m")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_solution_status(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(12, 4))

    plt.scatter(
        df["time_seconds"] / 3600,
        df["Q"],
        s=5
    )

    plt.yticks(
        [1, 2, 5],
        ["FIX", "FLOAT", "SINGLE"]
    )

    plt.xlabel("Time from start, hours")
    plt.ylabel("RTKLIB solution status")
    plt.title("RTK solution status")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_rms_timeseries(df: pd.DataFrame, output_path: Path):
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["time_seconds"] / 3600,
        df["horizontal_error_m_rms_5min"],
        linewidth=2.0,
        label="Horizontal RMS, 5-min rolling window"
    )

    plt.plot(
        df["time_seconds"] / 3600,
        df["vertical_error_m_rms_5min"],
        linewidth=2.0,
        label="Vertical RMS, 5-min rolling window"
    )

    plt.xlabel("Time from start, hours")
    plt.ylabel("Rolling RMS error, m")
    plt.title("RTK rolling RMS errors")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


# ============================================================
# 9. MAIN PIPELINE
# ============================================================

def process_ppp():
    run_ppp()

    df = read_pos_file(PPP_POS)
    df = add_position_errors(df)

    df = add_rolling_mean_by_time(
        df,
        columns=["horizontal_error_m", "vertical_error_m"],
        window_seconds=300
    )

    df = add_rolling_rms_by_time(
        df,
        columns=["horizontal_error_m", "vertical_error_m"],
        window_seconds=300
    )

    metrics = compute_ppp_metrics(df)

    df.to_csv(CSV_DIR / "ppp_epoch_solution.csv", index=False)
    metrics.to_csv(CSV_DIR / "ppp_metrics.csv", index=False)

    plot_error_timeseries(
        df,
        FIG_DIR / "ppp_errors_timeseries.png",
        "PPP positioning errors"
    )

    return df, metrics


def process_rtk():
    run_rtk()

    df = read_pos_file(RTK_POS)
    df = add_position_errors(df)
    df["solution_type"] = df["Q"].apply(solution_type)

    df = add_rolling_mean_by_time(
        df,
        columns=["horizontal_error_m", "vertical_error_m"],
        window_seconds=300
    )

    df = add_rolling_rms_by_time(
        df,
        columns=["horizontal_error_m", "vertical_error_m"],
        window_seconds=300
    )

    metrics = compute_rtk_metrics(df)

    df.to_csv(CSV_DIR / "rtk_epoch_solution.csv", index=False)
    metrics.to_csv(CSV_DIR / "rtk_metrics.csv", index=False)

    plot_error_timeseries(
        df,
        FIG_DIR / "rtk_errors_timeseries.png",
        "RTK positioning errors"
    )

    plot_solution_status(
        df,
        FIG_DIR / "rtk_solution_status.png"
    )

    plot_rms_timeseries(
        df,
        FIG_DIR / "rtk_rms_errors.png"
    )

    return df, metrics


if __name__ == "__main__":

    print("Running PPP processing...")
    ppp_df, ppp_metrics = process_ppp()

    print("Running RTK processing...")
    rtk_df, rtk_metrics = process_rtk()

    print("PPP metrics:")
    print(ppp_metrics)

    print("RTK metrics:")
    print(rtk_metrics)

    print("Done.")