from pathlib import Path
import subprocess
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pyproj import Transformer, Geod
from datetime import datetime, timedelta, timezone
import matplotlib.dates as mdates
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# plt.rcParams["font.family"] = "Liberation Serif"
plt.rcParams["font.size"] = 14
plt.rcParams["axes.titlesize"] = 14
plt.rcParams["axes.labelsize"] = 14
plt.rcParams["legend.fontsize"] = 14
plt.rcParams["xtick.labelsize"] = 14
plt.rcParams["ytick.labelsize"] = 14


RTKLIB_BIN = "rnx2rtkp"

WORKDIR = Path(__file__).resolve().parents[1]

DATA_DIR = WORKDIR / "data"
CONFIG_DIR = WORKDIR / "configs"
RESULTS_DIR = WORKDIR / "results"

RAW_POS_DIR = RESULTS_DIR / "raw_pos"
CSV_DIR = RESULTS_DIR / "csv"
FIG_DIR = RESULTS_DIR / "figures"

RAW_POS_DIR.mkdir(parents=True, exist_ok=True)
CSV_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# USER SETTINGS
# ============================================================

ROVER_PREFIX = "thu2"
BASE_PREFIX = "reso"

YEAR_SHORT = "23"

# DOY 306–312: 2–8 Nov 2023
DOYS = list(range(306, 313))

NAV_TEMPLATE = "brdc{doy:03d}0.23n"

# Если используешь old-style IGS:
# 2023-11-02 -> igs22864
# 2023-11-03 -> igs22865
# 2023-11-04 -> igs22866
# 2023-11-05 -> igs22870
# ...
SP3_BY_DOY = {
    306: "IGS0DEMFIN_20233060000_01D_05M_ORB.SP3",
    307: "IGS0DEMFIN_20233070000_01D_05M_ORB.SP3",
    308: "IGS0DEMFIN_20233080000_01D_05M_ORB.SP3",
    309: "IGS0DEMFIN_20233090000_01D_05M_ORB.SP3",
    310: "IGS0DEMFIN_20233100000_01D_05M_ORB.SP3",
    311: "IGS0DEMFIN_20233110000_01D_05M_ORB.SP3",
    312: "IGS0DEMFIN_20233120000_01D_05M_ORB.SP3",
}

CLK_BY_DOY = {
    306: "IGS0DEMFIN_20233060000_01D_30S_CLK.CLK",
    307: "IGS0DEMFIN_20233070000_01D_30S_CLK.CLK",
    308: "IGS0DEMFIN_20233080000_01D_30S_CLK.CLK",
    309: "IGS0DEMFIN_20233090000_01D_30S_CLK.CLK",
    310: "IGS0DEMFIN_20233100000_01D_30S_CLK.CLK",
    311: "IGS0DEMFIN_20233110000_01D_30S_CLK.CLK",
    312: "IGS0DEMFIN_20233120000_01D_30S_CLK.CLK",
}


PPP_CONF = CONFIG_DIR / "ppp.conf"
RTK_CONF = CONFIG_DIR / "rtk.conf"


# Точные координаты rover THU2
ROVER_STATION = "THU200GRL"
ROVER_LAT = 76.5370
ROVER_LON = -68.8250
ROVER_HEIGHT = 36.0

# Точные координаты base RESO
BASE_STATION = "RESO00CAN"
BASE_LAT = 74.6910
BASE_LON = -94.8940
BASE_HEIGHT = 20.07

GPS_EPOCH = datetime(1980, 1, 6, tzinfo=timezone.utc)

def gps_week_tow_to_datetime(gps_week, tow):
    return GPS_EPOCH + timedelta(weeks=int(gps_week), seconds=float(tow))
# ============================================================
# BASELINE
# ============================================================

def baseline_length_km(rover_lat, rover_lon, base_lat, base_lon):
    geod = Geod(ellps="WGS84")
    _, _, dist_m = geod.inv(base_lon, base_lat, rover_lon, rover_lat)
    return dist_m / 1000.0


BASELINE_KM = baseline_length_km(
    ROVER_LAT, ROVER_LON,
    BASE_LAT, BASE_LON
)


# ============================================================
# RTKLIB RUNNERS
# ============================================================

def run_command(cmd, output_file):
    with output_file.open("w") as f:
        result = subprocess.run(
            cmd,
            stdout=f,
            stderr=subprocess.PIPE,
            text=True
        )

    if result.returncode != 0:
        print(f"Command failed: {' '.join(map(str, cmd))}")
        print(result.stderr)

    return result.returncode


def run_ppp(rover_obs, nav_file, sp3_file, clk_file, output_file):
    cmd = [
        RTKLIB_BIN,
        "-k", str(PPP_CONF),
        str(rover_obs),
        str(nav_file),
        str(sp3_file),
        str(clk_file),
    ]

    return run_command(cmd, output_file)


def run_rtk(rover_obs, base_obs, nav_file, output_file):
    cmd = [
        RTKLIB_BIN,
        "-k", str(RTK_CONF),
        str(rover_obs),
        str(base_obs),
        str(nav_file),
    ]

    return run_command(cmd, output_file)


# ============================================================
# READ .POS
# ============================================================

def read_pos_file(pos_file: Path) -> pd.DataFrame:
    rows = []

    with pos_file.open("r") as f:
        for line in f:
            if line.startswith("%") or not line.strip():
                continue

            parts = line.split()

            try:
                rows.append({
                    "gps_week": int(parts[0]),
                    "tow": float(parts[1]),
                    "lat": float(parts[2]),
                    "lon": float(parts[3]),
                    "height": float(parts[4]),
                    "Q": int(parts[5]),
                    "ns": int(parts[6]),
                })
            except Exception:
                continue

    df = pd.DataFrame(rows)

    if df.empty:
        raise ValueError(f"No valid solution rows found in {pos_file}")

    df["datetime"] = [
        gps_week_tow_to_datetime(w, t)
        for w, t in zip(df["gps_week"], df["tow"])
    ]

    df["time_seconds"] = (df["datetime"] - df["datetime"].iloc[0]).dt.total_seconds()
    df["time_hours"] = df["time_seconds"] / 3600.0

    return df


# ============================================================
# ERRORS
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
        [-np.sin(lon0),               np.cos(lon0),              0],
        [-np.sin(lat0)*np.cos(lon0), -np.sin(lat0)*np.sin(lon0), np.cos(lat0)],
        [ np.cos(lat0)*np.cos(lon0),  np.cos(lat0)*np.sin(lon0), np.sin(lat0)],
    ])

    east, north, up = rot @ dxyz
    return east, north, up


def add_position_errors(df):
    errors = []

    for _, row in df.iterrows():
        east, north, up = enu_error(
            ROVER_LAT,
            ROVER_LON,
            ROVER_HEIGHT,
            row["lat"],
            row["lon"],
            row["height"],
        )

        errors.append({
            "east_error_m": east,
            "north_error_m": north,
            "vertical_error_m": up,
            "horizontal_error_m": np.sqrt(east**2 + north**2),
        })

    return pd.concat(
        [df.reset_index(drop=True), pd.DataFrame(errors)],
        axis=1
    )


def solution_type(q):
    if q == 1:
        return "FIX"
    if q == 2:
        return "FLOAT"
    if q == 5:
        return "SINGLE"
    if q == 6:
        return "PPP"
    return "OTHER"


# ============================================================
# ROLLING
# ============================================================

def add_rolling_5min(df):
    df = df.copy()

    time_index = pd.to_timedelta(df["time_seconds"], unit="s")
    tmp = df.set_index(time_index)

    for col in ["horizontal_error_m", "vertical_error_m"]:
        df[f"{col}_roll_5min"] = (
            tmp[col]
            .rolling("300s", min_periods=1)
            .mean()
            .to_numpy()
        )

        df[f"{col}_rms_5min"] = np.sqrt(
            tmp[col]
            .pow(2)
            .rolling("300s", min_periods=1)
            .mean()
        ).to_numpy()

    return df


# ============================================================
# METRICS
# ============================================================

def compute_ppp_metrics(df, doy):
    return pd.DataFrame([{
        "mode": "PPP",
        "station": ROVER_STATION,
        "doy": doy,
        "total_epochs": len(df),
        "horizontal_rms_m": np.sqrt(np.mean(df["horizontal_error_m"] ** 2)),
        "vertical_rms_m": np.sqrt(np.mean(df["vertical_error_m"] ** 2)),
        "mean_horizontal_error_m": df["horizontal_error_m"].mean(),
        "mean_vertical_error_m": df["vertical_error_m"].mean(),
        "median_horizontal_error_m": df["horizontal_error_m"].median(),
        "median_vertical_error_m": df["vertical_error_m"].median(),
        "p95_horizontal_error_m": df["horizontal_error_m"].quantile(0.95),
        "p95_vertical_error_m": df["vertical_error_m"].abs().quantile(0.95),
    }])


def compute_rtk_metrics(df, doy):
    total = len(df)

    fixed = int((df["Q"] == 1).sum())
    floating = int((df["Q"] == 2).sum())
    single = int((df["Q"] == 5).sum())

    return pd.DataFrame([{
        "mode": "RTK",
        "rover_station": ROVER_STATION,
        "base_station": BASE_STATION,
        "doy": doy,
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
        "single_rate": single / total if total > 0 else np.nan,
    }])


# ============================================================
# PLOTS
# ============================================================

def plot_error_timeseries(df, output_path, title):
    plt.figure(figsize=(12, 6))

    plt.plot(df["time_hours"], df["horizontal_error_m"], linewidth=0.6, label="Horizontal error")
    plt.plot(df["time_hours"], df["vertical_error_m"], linewidth=0.6, label="Vertical error")

    plt.plot(
        df["time_hours"],
        df["horizontal_error_m_roll_5min"],
        linewidth=2.0,
        alpha=0.5,
        label="Horizontal, 5-min rolling mean"
    )

    plt.plot(
        df["time_hours"],
        df["vertical_error_m_roll_5min"],
        linewidth=2.0,
        alpha=0.5,
        label="Vertical, 5-min rolling mean"
    )

    plt.xlabel("Time from start, hours")
    plt.ylabel("Error, m")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_solution_status(df, output_path, title):
    plt.figure(figsize=(12, 4))

    plt.scatter(df["time_hours"], df["Q"], s=4)

    plt.yticks([1, 2, 5, 6], ["FIX", "FLOAT", "SINGLE", "PPP"])

    plt.xlabel("Time from start, hours")
    plt.ylabel("Solution status")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


def plot_rms_timeseries(df, output_path, title):
    plt.figure(figsize=(12, 6))

    plt.plot(
        df["time_hours"],
        df["horizontal_error_m_rms_5min"],
        linewidth=2.0,
        label="Horizontal RMS, 5-min rolling"
    )

    plt.plot(
        df["time_hours"],
        df["vertical_error_m_rms_5min"],
        linewidth=2.0,
        label="Vertical RMS, 5-min rolling"
    )

    plt.xlabel("Time from start, hours")
    plt.ylabel("Rolling RMS error, m")
    plt.title(title)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()


class StormTimeFormatter(mdates.DateFormatter):
    def __call__(self, x, pos=None):
        dt = mdates.num2date(x)

        if dt.minute == 0 and dt.hour == 0:
            return dt.strftime("%d.%m.%Y\n%H:%M")

        if dt.minute == 0 and dt.hour == 12:
            return dt.strftime("%H:%M")

        return ""

def plot_combined_storm_figure(ppp_all_df, rtk_all_df, output_path):
    start_time = datetime(2023, 11, 2, 0, 0, tzinfo=timezone.utc)
    end_time = datetime(2023, 11, 9, 0, 0, tzinfo=timezone.utc)

    fig, axes = plt.subplots(
        4,
        1,
        figsize=(16, 12),
        sharex=True,
        gridspec_kw={"height_ratios": [1, 1, 1, 0.7]}
    )

    ax1, ax2, ax3, ax4 = axes

    # 1. PPP errors
    ax1.plot(
        ppp_all_df["datetime"],
        ppp_all_df["horizontal_error_m"],
        linewidth=1.6,
        label="PPP horizontal error",
        color='red'
    )
    ax1.plot(
        ppp_all_df["datetime"],
        ppp_all_df["vertical_error_m"],
        linewidth=1.6,
        label="PPP vertical error",
        color="blue"
    )
    # ax1.plot(
    #     ppp_all_df["datetime"],
    #     ppp_all_df["horizontal_error_m_roll_5min"],
    #     linewidth=1.6,
    #     alpha=0.45,
    #     label="PPP horizontal, 5-min mean"
    # )
    # ax1.plot(
    #     ppp_all_df["datetime"],
    #     ppp_all_df["vertical_error_m_roll_5min"],
    #     linewidth=1.6,
    #     alpha=0.45,
    #     label="PPP vertical, 5-min mean"
    # )
    ax1.set_ylabel("PPP error, m")
    ax1.set_title("PPP positioning errors")
    ax1.grid(True, alpha=0.3)
    # ax1.legend(loc="upper right")

    # 2. RTK errors
    ax2.plot(
        rtk_all_df["datetime"],
        rtk_all_df["horizontal_error_m"],
        linewidth=0.7,
        label="RTK horizontal error",
        color="red"
    )
    ax2.plot(
        rtk_all_df["datetime"],
        rtk_all_df["vertical_error_m"],
        linewidth=0.7,
        label="RTK vertical error",
        color="blue"
    )
    # ax2.plot(
    #     rtk_all_df["datetime"],
    #     rtk_all_df["horizontal_error_m_roll_5min"],
    #     linewidth=1.6,
    #     alpha=0.45,
    #     label="RTK horizontal, 5-min mean"
    # )
    # ax2.plot(
    #     rtk_all_df["datetime"],
    #     rtk_all_df["vertical_error_m_roll_5min"],
    #     linewidth=1.6,
    #     alpha=0.45,
    #     label="RTK vertical, 5-min mean"
    # )
    ax2.set_ylabel("RTK error, m")
    ax2.set_title("RTK positioning errors")
    ax2.grid(True, alpha=0.3)
    # ax2.legend(loc="upper right")

    # 3. RTK rolling RMS
    ax3.plot(
        rtk_all_df["datetime"],
        rtk_all_df["horizontal_error_m_rms_5min"],
        linewidth=0.7,
        label="RTK horizontal RMS, 5-min",
        color="red"
    )
    ax3.plot(
        rtk_all_df["datetime"],
        rtk_all_df["vertical_error_m_rms_5min"],
        linewidth=0.7,
        label="RTK vertical RMS, 5-min",
        color="blue"
    )
    ax3.set_ylabel("RTK RMS, m")
    ax3.set_title("RTK rolling RMS errors")
    ax3.grid(True, alpha=0.3)
    # ax3.legend(loc="upper right")

    # 4. RTK solution status
    ax4.scatter(
        rtk_all_df["datetime"],
        rtk_all_df["Q"],
        s=3,
        color="black"
    )
    ax4.set_ylim(0.5, 6.5)

    ax4.set_yticks([1, 2, 5, 6])
    ax4.set_yticklabels(["FIX", "FLOAT", "SINGLE", "PPP"])
    ax4.set_ylabel("Status")
    ax4.set_title("RTK solution status")
    ax4.grid(True, alpha=0.3)

    for ax in axes[:-1]:
        ax.tick_params(labelbottom=False)

    for ax in axes:
        ax.set_xlim(start_time, end_time)
        ax.xaxis.set_major_locator(mdates.HourLocator(interval=1))
        ax.xaxis.set_major_formatter(StormTimeFormatter("%H:%M"))

    ax4.set_xlabel("Time, UTC")
    plt.setp(ax4.get_xticklabels(), rotation=0, ha="center")

    fig.tight_layout()
    fig.savefig(output_path, dpi=900)
    plt.close(fig)

# ============================================================
# PROCESS ONE DAY
# ============================================================

def process_one_day(doy):
    print(f"\nProcessing DOY {doy}...")

    rover_obs = DATA_DIR / "obs" / f"{ROVER_PREFIX}{doy:03d}0.{YEAR_SHORT}o"
    base_obs = DATA_DIR / "obs" / f"{BASE_PREFIX}{doy:03d}0.{YEAR_SHORT}o"
    nav_file = DATA_DIR / "nav" / NAV_TEMPLATE.format(doy=doy)
    sp3_file = DATA_DIR / "products" / SP3_BY_DOY[doy]
    clk_file = DATA_DIR / "products" / CLK_BY_DOY[doy]

    for f in [rover_obs, base_obs, nav_file, sp3_file, clk_file]:
        if not f.exists():
            raise FileNotFoundError(f"Missing file: {f}")

    ppp_pos = RAW_POS_DIR / f"ppp_{ROVER_STATION}_{doy}.pos"
    rtk_pos = RAW_POS_DIR / f"rtk_{ROVER_STATION}_{BASE_STATION}_{doy}.pos"

    run_ppp(rover_obs, nav_file, sp3_file, clk_file, ppp_pos)
    run_rtk(rover_obs, base_obs, nav_file, rtk_pos)

    # PPP
    ppp_df = read_pos_file(ppp_pos)
    ppp_df = add_position_errors(ppp_df)
    ppp_df["solution_type"] = ppp_df["Q"].apply(solution_type)
    ppp_df = add_rolling_5min(ppp_df)

    ppp_metrics = compute_ppp_metrics(ppp_df, doy)

    ppp_df.to_csv(CSV_DIR / f"ppp_epoch_solution_{doy}.csv", index=False)
    ppp_metrics.to_csv(CSV_DIR / f"ppp_metrics_{doy}.csv", index=False)

    plot_error_timeseries(
        ppp_df,
        FIG_DIR / f"ppp_errors_timeseries_{doy}.png",
        f"PPP errors, {ROVER_STATION}, DOY {doy}"
    )

    # RTK
    rtk_df = read_pos_file(rtk_pos)
    rtk_df = add_position_errors(rtk_df)
    rtk_df["solution_type"] = rtk_df["Q"].apply(solution_type)
    rtk_df = add_rolling_5min(rtk_df)

    rtk_metrics = compute_rtk_metrics(rtk_df, doy)

    rtk_df.to_csv(CSV_DIR / f"rtk_epoch_solution_{doy}.csv", index=False)
    rtk_metrics.to_csv(CSV_DIR / f"rtk_metrics_{doy}.csv", index=False)

    plot_error_timeseries(
        rtk_df,
        FIG_DIR / f"rtk_errors_timeseries_{doy}.png",
        f"RTK errors, {ROVER_STATION}-{BASE_STATION}, DOY {doy}"
    )

    plot_solution_status(
        rtk_df,
        FIG_DIR / f"rtk_solution_status_{doy}.png",
        f"RTK solution status, {ROVER_STATION}-{BASE_STATION}, DOY {doy}"
    )

    plot_rms_timeseries(
        rtk_df,
        FIG_DIR / f"rtk_rms_errors_{doy}.png",
        f"RTK rolling RMS, {ROVER_STATION}-{BASE_STATION}, DOY {doy}"
    )

    return ppp_metrics, rtk_metrics, ppp_df, rtk_df


# ============================================================
# MAIN
# ============================================================

def main():
    print(f"Baseline length: {BASELINE_KM:.2f} km")

    ppp_metrics_all = []
    rtk_metrics_all = []

    ppp_epoch_all = []
    rtk_epoch_all = []

    for doy in DOYS:
        try:
            ppp_metrics, rtk_metrics, ppp_df, rtk_df = process_one_day(doy)

            ppp_metrics_all.append(ppp_metrics)
            rtk_metrics_all.append(rtk_metrics)

            ppp_epoch_all.append(ppp_df)
            rtk_epoch_all.append(rtk_df)

        except Exception as e:
            print(f"Failed DOY {doy}: {e}")

    if ppp_metrics_all:
        pd.concat(ppp_metrics_all, ignore_index=True).to_csv(
            CSV_DIR / "ppp_metrics_all.csv",
            index=False
        )

    if rtk_metrics_all:
        pd.concat(rtk_metrics_all, ignore_index=True).to_csv(
            CSV_DIR / "rtk_metrics_all.csv",
            index=False
        )

    if ppp_epoch_all and rtk_epoch_all:
        ppp_all_df = pd.concat(ppp_epoch_all, ignore_index=True)
        rtk_all_df = pd.concat(rtk_epoch_all, ignore_index=True)

        ppp_all_df.to_csv(CSV_DIR / "ppp_epoch_solution_all.csv", index=False)
        rtk_all_df.to_csv(CSV_DIR / "rtk_epoch_solution_all.csv", index=False)

        plot_combined_storm_figure(
            ppp_all_df,
            rtk_all_df,
            FIG_DIR / "combined_ppp_rtk_20231102_20231109.png"
        )

    print("Done.")

if __name__ == "__main__":
    main()