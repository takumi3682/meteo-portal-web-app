import io
from pathlib import Path
import duckdb
import matplotlib.dates as mdates
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import datetime
import streamlit as st
from meteo_lib import core_v4 as cv4
import plotly.graph_objects as go

# ==============================================================================
# ページ設定 & フォント設定（Mac / Linux / Streamlit Cloud 両対応）
# ==============================================================================
st.set_page_config(
    page_title="気象要素時系列ビューア",
    page_icon="🌦️",
    layout="wide",
)


def setup_japanese_font() -> None:
    """MacおよびLinux(Streamlit Cloud)環境で日本語フォントを自動設定する"""
    # リポジトリ内に同梱されたフォントがあれば優先登録（例: fonts/ipaexg.ttf 等）
    font_candidates = [
        Path("fonts/ipaexg.ttf"),
        Path("fonts/NotoSansJP-Regular.ttf"),
        Path("/usr/share/fonts/opentype/ipaexfont-gothic/ipaexg.ttf"),
        Path("/usr/share/fonts/truetype/fonts-japanese-gothic.ttf"),
    ]
    custom_names = []
    for fp in font_candidates:
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            prop = font_manager.FontProperties(fname=str(fp))
            custom_names.append(prop.get_name())

    plt.rcParams["font.sans-serif"] = custom_names + [
        "Hiragino Sans",
        "Hiragino Kaku Gothic ProN",
        "AppleGothic",
        "IPAexGothic",
        "Noto Sans CJK JP",
        "Yu Gothic",
        "Meiryo",
    ]
    plt.rcParams["axes.unicode_minus"] = False


setup_japanese_font()

# ==============================================================================
# ストレージ環境の自動判定（ローカル外付けSSD vs Streamlit Cloud）
# ==============================================================================
LOCAL_JMA_DIR = Path("/Volumes/Transcend/projects/MetData/JMA")
IS_LOCAL_STORAGE = LOCAL_JMA_DIR.exists()
BASE_DIR = LOCAL_JMA_DIR if IS_LOCAL_STORAGE else None

WIND_DIR_DICT = {
    "北": 360.0, "北北東": 22.5, "北東": 45.0, "東北東": 67.5,
    "東": 90.0, "東南東": 112.5, "南東": 135.0, "南南東": 157.5,
    "南": 180.0, "南南西": 202.5, "南西": 225.0, "西南西": 247.5,
    "西": 270.0, "西北西": 292.5, "北西": 315.0, "北北西": 337.5,
    "静穏": 0.0,
}

# ==============================================================================
# ユーティリティ関数
# ==============================================================================
# リポジトリ内の data/地点コード.csv を指す（無ければ None でデフォルトにフォールバック）
APP_ROOT = Path(__file__).resolve().parent
LOCAL_AMD_CSV = APP_ROOT / "data" / "地点コード.csv"
AMD_CSV_PATH = str(LOCAL_AMD_CSV) if LOCAL_AMD_CSV.exists() else None


@st.cache_data
def get_station_catalog() -> dict[str, list[str]]:
    """都道府県名 -> 地点名リスト の辞書を作成"""
    amd_df = cv4._load_amd_list(path=AMD_CSV_PATH)
    catalog: dict[str, list[str]] = {}
    for pref_name, prec_no in cv4.prec_list.items():
        places = amd_df.loc[amd_df["prec_no"] == prec_no, "Name"].dropna().tolist()
        if places:
            catalog[pref_name] = places
    return catalog

# 統合Parquetの datetime が UTC基準(naive) なら True、すでに日本時間(JST naive) なら False
ARCHIVE_PARQUET_IS_UTC = True

def normalize_parquet_dt(s: pd.Series, is_utc_naive: bool = True) -> pd.Series:
    """Parquetのtimestampを日本時間(JST)のnaive datetimeに統一する"""
    dt = pd.to_datetime(s)
    if dt.dt.tz is not None:
        return dt.dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    if is_utc_naive:
        return dt.dt.tz_localize("UTC").dt.tz_convert("Asia/Tokyo").dt.tz_localize(None)
    return dt


def get_default_period() -> tuple[pd.Timestamp, pd.Timestamp]:
    """常に最新の1日分（前日 00:00 〜 当日 00:00）をデフォルトにする"""
    today_00 = pd.Timestamp.now().normalize()
    return today_00 - pd.Timedelta(days=1), today_00


def calc_dewpoint(temp_c: pd.Series, rh_pct: pd.Series) -> pd.Series:
    """気温(℃)と相対湿度(%)から露点温度(℃)を算出（Magnus式）"""
    a, b = 17.625, 243.04
    rh_safe = rh_pct.clip(lower=0.1, upper=100.0)
    alpha = np.log(rh_safe / 100.0) + (a * temp_c) / (b + temp_c)
    return (b * alpha) / (a - alpha)


@st.cache_data(ttl=3600, show_spinner=False)
def fetch_one_day_cached(
    pref: str,
    place: str,
    prec: int,
    block: int,
    station_class: str,
    freq: str,
    year: int,
    month: int,
    day: int,
) -> tuple[pd.DataFrame, dict]:
    """オンメモリキャッシュ付き1日取得関数（クラウド環境・再描画時の高速化）"""
    st_obj = cv4.Station(pref=pref, place=place, prec=prec, block=block, station_class=station_class)
    df_d, meta = cv4.fetch_one_day(
        station=st_obj,
        freq=freq,
        year=year,
        month=month,
        day=day,
        sleep_sec=0.4,
    )
    df_d = cv4.ensure_datetime_column(df_d, "datetime")
    return df_d, meta


# ==============================================================================
# データ取得関数（ローカルParquet優先＋不足分JMA補完 / クラウド自動対応）
# ==============================================================================
def _query_archive_parquet(
    parquet_file: Path,
    t0: pd.Timestamp,
    t1: pd.Timestamp,
) -> pd.DataFrame:
    """地点別の統合Parquetから指定期間前後をDuckDBで高速抽出する"""
    if parquet_file is None or not parquet_file.exists():
        return pd.DataFrame()

    q_start = (t0 - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    q_end = (t1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
    con = duckdb.connect()
    query = f"""
    SELECT *
    FROM read_parquet('{parquet_file.resolve()}')
    WHERE CAST(datetime AS TIMESTAMP) BETWEEN '{q_start}' AND '{q_end}'
    ORDER BY datetime;
    """
    df_local = con.execute(query).df()
    con.close()

    if not df_local.empty:
        df_local["date"] = normalize_parquet_dt(df_local["datetime"], ARCHIVE_PARQUET_IS_UTC)
    return df_local


def load_met_data_st(
    station: cv4.Station,
    interval: str,
    start_dt: str,
    end_dt: str,
    save_cache: bool = True,
) -> pd.DataFrame:
    b_str = f"b{int(station.block):05d}"
    t0 = pd.to_datetime(start_dt)
    t1 = pd.to_datetime(end_dt)
    req_days = set(pd.date_range(t0.normalize(), t1.normalize(), freq="D").date)

    # ------------------------------------------------------------------
    # A. 毎時データ (hourly)
    # ------------------------------------------------------------------
    if interval == "hourly":
        station_dir = (BASE_DIR / "hourly" / b_str) if IS_LOCAL_STORAGE else None
        parquet_file = (station_dir / f"{b_str}.parquet") if station_dir else None

        # 1) 統合Parquetから抽出
        df_local = _query_archive_parquet(parquet_file, t0, t1) if IS_LOCAL_STORAGE else pd.DataFrame()

        # 2) ローカルに1件もレコードがない日だけを不足日とする（3時間観測時代もそのまま採用）
        have_days = set(df_local["date"].dt.date.unique()) if not df_local.empty else set()
        missing_days = sorted(req_days - have_days)

        # 3) 不足日があれば気象庁サイトから補完（古い未公開年代などでエラーが出てもスキップ）
        dfs_hourly = [df_local] if not df_local.empty else []
        if missing_days:
            if IS_LOCAL_STORAGE and station_dir is not None:
                station_dir.mkdir(parents=True, exist_ok=True)

            progress_text = f"気象庁サイトから毎時データを補完中 ({station.place})..."
            bar = st.progress(0.0, text=progress_text)

            for idx, d in enumerate(missing_days):
                day_pq = (station_dir / f"{d:%Y-%m-%d}.parquet") if station_dir else None
                if day_pq is not None and day_pq.exists():
                    df_d = pd.read_parquet(day_pq)
                    df_d["date"] = normalize_parquet_dt(df_d["datetime"], is_utc_naive=True)
                    dfs_hourly.append(df_d)
                else:
                    try:
                        df_d, meta = fetch_one_day_cached(
                            station.pref, station.place, station.prec, station.block, station.station_class,
                            "hourly", d.year, d.month, d.day
                        )
                        if not df_d.empty:
                            if IS_LOCAL_STORAGE and save_cache and station_dir is not None:
                                cv4.save_dataset(
                                    df_d,
                                    out_dir=station_dir,
                                    basename=f"{d:%Y-%m-%d}",
                                    export_csv=False,
                                    parquet_metadata=meta,
                                )
                                df_d = pd.read_parquet(day_pq)
                                df_d["date"] = normalize_parquet_dt(df_d["datetime"], is_utc_naive=True)
                            else:
                                df_d = df_d.copy()
                                df_d["date"] = pd.to_datetime(df_d["datetime"])
                            dfs_hourly.append(df_d)
                    except Exception:
                        pass

                bar.progress((idx + 1) / len(missing_days), text=f"{progress_text} [{idx + 1}/{len(missing_days)}日]")

            bar.empty()

        if not dfs_hourly:
            return pd.DataFrame()

        df = pd.concat(dfs_hourly, ignore_index=True)
        df = (
            df[(df["date"] >= t0) & (df["date"] <= t1)]
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )

        if df.empty:
            return df

        df["ws"] = pd.to_numeric(df.get("wind_speed"), errors="coerce")
        df["wind_dir_str"] = df.get("wind_dir")
        df["gust"] = np.nan
        return df

    # ------------------------------------------------------------------
    # B. 10分値データ (10min)
    # ------------------------------------------------------------------
    elif interval == "10min":
        dfs = []

        # 1) 統合Parquet (JMA/10min/bXXXXX/bXXXXX.parquet) があれば優先抽出
        if IS_LOCAL_STORAGE and BASE_DIR is not None:
            year_files = [
                BASE_DIR / "10min" / b_str / f"{y}.parquet"
                for y in range(t0.year, t1.year + 1)
                if (BASE_DIR / "10min" / b_str / f"{y}.parquet").exists()
            ]
            if year_files:
                q_start = (t0 - pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
                q_end = (t1 + pd.Timedelta(days=1)).strftime("%Y-%m-%d %H:%M:%S")
                sources_str = ", ".join(f"'{p.resolve()}'" for p in year_files)
                con = duckdb.connect()
                df_local_10 = con.execute(f"""
                    SELECT *
                    FROM read_parquet([{sources_str}], union_by_name = true)
                    WHERE CAST(datetime AS TIMESTAMP) BETWEEN '{q_start}' AND '{q_end}'
                    ORDER BY datetime;
                """).df()
                con.close()
                if not df_local_10.empty:
                    df_local_10["date"] = normalize_parquet_dt(df_local_10["datetime"], ARCHIVE_PARQUET_IS_UTC)
                    dfs.append(df_local_10)

        # df_local_10 が未定義になる場合も考慮
        have_days = set(dfs[0]["date"].dt.date.unique()) if dfs else set()
        missing_days = sorted(req_days - have_days)

        # 2) 統合Parquetでカバーされていない日がある場合のみ、月次キャッシュまたはWebから取得
        if missing_days:
            if IS_LOCAL_STORAGE and BASE_DIR is not None:
                monthly_dir = BASE_DIR / "10min_monthly" / b_str
                monthly_dir.mkdir(parents=True, exist_ok=True)
                missing_months = sorted({pd.Period(d, freq="M") for d in missing_days})

                for ym in missing_months:
                    pq_month = monthly_dir / f"{ym}.parquet"
                    if pq_month.exists():
                        df_m = pd.read_parquet(pq_month)
                        df_m["date"] = normalize_parquet_dt(df_m["datetime"], is_utc_naive=True)
                        dfs.append(df_m)
                    else:
                        m_start = ym.to_timestamp()
                        m_end = min((ym + 1).to_timestamp() - pd.Timedelta(days=1), pd.Timestamp.now().normalize())
                        days = pd.date_range(m_start, m_end, freq="D")
                        day_dfs = []

                        progress_text = f"気象庁サイトから10分データを取得中 ({station.place} / {ym})..."
                        bar = st.progress(0.0, text=progress_text)

                        for idx, d in enumerate(days):
                            try:
                                df_d, _ = fetch_one_day_cached(
                                    station.pref, station.place, station.prec, station.block, station.station_class,
                                    "10min", d.year, d.month, d.day
                                )
                                if not df_d.empty:
                                    day_dfs.append(df_d)
                            except Exception:
                                pass
                            bar.progress((idx + 1) / len(days), text=f"{progress_text} [{idx + 1}/{len(days)}日]")

                        bar.empty()
                        if day_dfs:
                            df_m = pd.concat(day_dfs, ignore_index=True).sort_values("datetime")
                            if save_cache:
                                cv4.save_dataset(
                                    df_m,
                                    out_dir=monthly_dir,
                                    basename=str(ym),
                                    export_csv=False,
                                    parquet_metadata={"prec_no": station.prec, "block_no": station.block, "freq": "10min"},
                                )
                                df_m = pd.read_parquet(pq_month)
                                df_m["date"] = normalize_parquet_dt(df_m["datetime"], is_utc_naive=True)
                                st.toast(f"キャッシュ保存完了: {ym}.parquet", icon="💾")
                            else:
                                df_m = df_m.copy()
                                df_m["date"] = pd.to_datetime(df_m["datetime"])
                            dfs.append(df_m)
            else:
                # クラウド環境
                progress_text = f"気象庁サイトから10分データを取得中 ({station.place})..."
                bar = st.progress(0.0, text=progress_text)
                for idx, d in enumerate(missing_days):
                    try:
                        df_d, _ = fetch_one_day_cached(
                            station.pref, station.place, station.prec, station.block, station.station_class,
                            "10min", d.year, d.month, d.day
                        )
                        if not df_d.empty:
                            df_d = df_d.copy()
                            df_d["date"] = pd.to_datetime(df_d["datetime"])
                            dfs.append(df_d)
                    except Exception:
                        pass
                    bar.progress((idx + 1) / len(missing_days), text=f"{progress_text} [{idx + 1}/{len(missing_days)}日]")
                bar.empty()

        if not dfs:
            return pd.DataFrame()

        df = pd.concat(dfs, ignore_index=True)
        df = (
            df[(df["date"] >= t0) & (df["date"] <= t1)]
            .drop_duplicates(subset=["date"], keep="last")
            .sort_values("date")
            .reset_index(drop=True)
        )

        if df.empty:
            return df

        df["ws"] = pd.to_numeric(df.get("wind_speed_mean"), errors="coerce")
        df["wind_dir_str"] = df.get("wind_dir_mean")
        df["gust"] = pd.to_numeric(df.get("wind_gust"), errors="coerce")
        return df

    else:
        raise ValueError(f"未対応の interval: {interval}")

# ==============================================================================
# グラフ描画関数
# ==============================================================================
def create_met_figure(
    df: pd.DataFrame,
    station: cv4.Station,
    interval: str,
    start_dt: str,
    moisture_mode: str,
    show_gust: bool,
    barb_step: int,
) -> plt.Figure:
    df = df.copy()
    df["wd"] = df["wind_dir_str"].astype(str).str.strip().map(WIND_DIR_DICT)
    df["precip_clean"] = pd.to_numeric(df.get("precip"), errors="coerce").fillna(0.0)
    df["temp_clean"] = pd.to_numeric(df.get("temp"), errors="coerce")
    df["rh_clean"] = pd.to_numeric(df.get("rh"), errors="coerce")

    if "dewpoint" in df.columns:
        td_raw = pd.to_numeric(df["dewpoint"], errors="coerce")
        df["td_clean"] = td_raw.fillna(calc_dewpoint(df["temp_clean"], df["rh_clean"]))
    else:
        df["td_clean"] = calc_dewpoint(df["temp_clean"], df["rh_clean"])

    has_pres = False
    pres_label = ""
    if "pres_msl" in df.columns and df["pres_msl"].notna().any():
        df["pres_clean"] = pd.to_numeric(df["pres_msl"], errors="coerce")
        pres_label = "海面気圧 (hPa)"
        has_pres = True
    elif "pres_local" in df.columns and df["pres_local"].notna().any():
        df["pres_clean"] = pd.to_numeric(df["pres_local"], errors="coerce")
        pres_label = "現地気圧 (hPa)"
        has_pres = True

    plot_gust = (interval == "10min") and show_gust and df["gust"].notna().any()

    fig, ax_temp = plt.subplots(figsize=(12, 5.4), dpi=300)
    dates = df["date"]
    lines_for_legend = []

    # 観測間隔が2時間以上（3時間毎観測など）の場合は点マーカーを表示
    valid_temp = df[["date", "temp_clean"]].dropna()
    is_coarse = (
        len(valid_temp) >= 2
        and valid_temp["date"].diff().median() >= pd.Timedelta(hours=2)
    )
    pt_marker = "o" if is_coarse else None
    pt_size = 2.5 if is_coarse else 0

    # --- 1) 左軸（第1軸）: 気温 + 露点温度 ---
    if not valid_temp.empty:
        p_temp, = ax_temp.plot(
            valid_temp["date"],
            valid_temp["temp_clean"],
            color="red",
            linewidth=1.6,
            marker=pt_marker,
            markersize=pt_size,
            label="気温 (℃)",
            zorder=5,
        )
        lines_for_legend.append(p_temp)

    if moisture_mode == "dewpoint" and df["td_clean"].notna().any():
        valid_td = df[["date", "td_clean"]].dropna()
        p_td, = ax_temp.plot(
            valid_td["date"],
            valid_td["td_clean"],
            color="darkorange",
            linestyle="--",
            linewidth=1.3,
            marker=pt_marker,
            markersize=pt_size,
            label="露点温度 (℃)",
            zorder=4,
        )
        lines_for_legend.append(p_td)
        ax_temp.set_ylabel("気温 / 露点温度 (℃)", color="red", fontsize=11)
        y_min_val = min(valid_temp["temp_clean"].min(), valid_td["td_clean"].min()) if not valid_temp.empty else valid_td["td_clean"].min()
        y_max_val = valid_temp["temp_clean"].max() if not valid_temp.empty else valid_td["td_clean"].max()
    else:
        ax_temp.set_ylabel("気温 (℃)", color="red", fontsize=11)
        y_min_val = valid_temp["temp_clean"].min() if not valid_temp.empty else 0.0
        y_max_val = valid_temp["temp_clean"].max() if not valid_temp.empty else 30.0

    ax_temp.tick_params(axis="y", labelcolor="red")
    ax_temp.grid(True, linestyle="--", alpha=0.4)

    t_span = max(y_max_val - y_min_val, 5.0)
    y_temp_bottom = np.floor(y_min_val - t_span * 0.22)
    y_temp_top = np.ceil(y_max_val + t_span * 0.45)
    ax_temp.set_ylim(y_temp_bottom, y_temp_top)

    # --- 2) 右第1軸: 降水量 + [最大瞬間風速 or 相対湿度] ---
    ax_right1 = ax_temp.twinx()
    bar_width = (1 / 24 * 0.8) if interval == "hourly" else (1 / 144 * 0.8)
    p_precip = ax_right1.bar(
        dates,
        df["precip_clean"],
        width=bar_width,
        color="green",
        alpha=0.85,
        label=f"降水量 ({'1時間' if interval == 'hourly' else '10分間'} mm)",
        zorder=2,
    )
    lines_for_legend.append(p_precip)

    right1_labels = ["降水量 (mm)"]
    right1_color = "green"
    max_r1 = max(df["precip_clean"].max() * 3.0, 10.0)

    if moisture_mode == "rh" and df["rh_clean"].notna().any():
        valid_rh = df[["date", "rh_clean"]].dropna()
        p_rh, = ax_right1.plot(
            valid_rh["date"],
            valid_rh["rh_clean"],
            color="teal",
            linestyle=":",
            linewidth=1.4,
            marker=pt_marker,
            markersize=pt_size,
            label="相対湿度 (%)",
            zorder=3,
        )
        lines_for_legend.append(p_rh)
        right1_labels.append("相対湿度 (%)")
        right1_color = "teal"
        max_r1 = max(max_r1, 105.0)

    if plot_gust:
        valid_gust = df[["date", "gust"]].dropna()
        p_gust, = ax_right1.plot(
            valid_gust["date"],
            valid_gust["gust"],
            color="tab:blue",
            linestyle="--",
            linewidth=1.2,
            alpha=0.85,
            label="最大瞬間風速 (m/s)",
            zorder=3,
        )
        lines_for_legend.append(p_gust)
        right1_labels.append("最大瞬間風速 (m/s)")
        right1_color = "tab:blue"
        max_r1 = max(max_r1, valid_gust["gust"].max() * 1.15)

    ax_right1.set_ylim(0, np.ceil(max_r1))
    ax_right1.set_ylabel(" / ".join(right1_labels), color=right1_color, fontsize=11)
    ax_right1.tick_params(axis="y", labelcolor=right1_color)

    # --- 3) 右第2軸（外側）: 気圧 ---
    if has_pres:
        valid_pres = df[["date", "pres_clean"]].dropna()
        ax_pres = ax_temp.twinx()
        ax_pres.spines["right"].set_position(("outward", 55))
        p_pres, = ax_pres.plot(
            valid_pres["date"],
            valid_pres["pres_clean"],
            color="purple",
            linewidth=1.5,
            linestyle="-.",
            marker=pt_marker,
            markersize=pt_size,
            label=pres_label,
            zorder=3,
        )
        ax_pres.set_ylabel(pres_label, color="purple", fontsize=11)
        ax_pres.tick_params(axis="y", labelcolor="purple")

        p_min, p_max = valid_pres["pres_clean"].min(), valid_pres["pres_clean"].max()
        p_span = max(p_max - p_min, 4.0)
        ax_pres.set_ylim(p_min - p_span * 0.2, p_max + p_span * 0.35)
        lines_for_legend.append(p_pres)

    # --- 4) 上部: 気象庁地上基準の矢羽 ---
    barb_y_level = y_temp_bottom + (y_temp_top - y_temp_bottom) * 0.82
    ax_temp.axhline(barb_y_level, color="black", linewidth=0.8, zorder=1)

    df_barb = df.dropna(subset=["wd", "ws"]).iloc[::barb_step].copy()
    rad = np.radians(df_barb["wd"])
    u = -df_barb["ws"] * np.sin(rad)
    v = -df_barb["ws"] * np.cos(rad)

    is_calm = (df_barb["ws"] == 0) | (
        df_barb["wind_dir_str"].astype(str).str.strip().isin(["静穏", "ｶﾙﾑ"])
    )
    u = np.where(is_calm, 0.0, u)
    v = np.where(is_calm, 0.0, v)

    x_nums = mdates.date2num(df_barb["date"])
    ax_temp.barbs(
        x_nums,
        np.full(len(df_barb), barb_y_level),
        u,
        v,
        length=6.0,
        barbcolor="black",
        flagcolor="black",
        linewidth=0.9,
        barb_increments=dict(half=2.5, full=5.0, flag=25.0),
        zorder=6,
    )

    ax_temp.text(
        0.015, 0.93,
        "風向・風速（気象庁地上基準：長矢羽=5m/s, 短矢羽=2.5m/s, 〇=静穏）",
        transform=ax_temp.transAxes,
        fontsize=9,
        va="top",
    )

    # --- 5) X軸・タイトル・1行横並び凡例 ---
    total_hours = (dates.max() - dates.min()).total_seconds() / 3600
    if total_hours <= 36:
        ax_temp.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
        ax_temp.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M\n(%m/%d)"))
    else:
        ax_temp.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 6)))
        ax_temp.xaxis.set_major_formatter(mdates.DateFormatter("%m/%d\n%H:%M"))

    pad_td = pd.Timedelta(hours=1) if interval == "hourly" else pd.Timedelta(minutes=20)
    ax_temp.set_xlim(dates.min() - pad_td, dates.max() + pad_td)

    labels = [l.get_label() for l in lines_for_legend]
    leg = ax_temp.legend(
        lines_for_legend,
        labels,
        loc="upper right",
        ncol=len(lines_for_legend),
        columnspacing=1.0,
        handletextpad=0.4,
        frameon=True,
        facecolor="white",
        framealpha=0.9,
        fontsize=8.5,
    )
    leg.set_zorder(10)

    interval_jp = "毎時" if interval == "hourly" else "10分値"
    start_str = start_dt[:10]
    ax_temp.set_title(
        f"{station.place}（{station.pref}）気象要素時系列図 [{interval_jp}] {start_str}",
        fontsize=13,
        pad=12,
    )

    fig.tight_layout()
    return fig

def _build_plotly_wind_barbs(df_barb: pd.DataFrame, y_paper: float = 0.83, x_end: float = 1.0) -> list[dict]:
    shapes = [
        dict(
            type="line",
            xref="paper", yref="paper",
            x0=0.0, x1=x_end, y0=y_paper, y1=y_paper,
            line=dict(color="black", width=0.8),
        )
    ]

    staff_len = 24.0
    barb_len = 11.0
    spacing = 4.2

    for _, row in df_barb.iterrows():
        dt_val = row["date"]
        ws = float(row["ws"])
        wd_str = str(row["wind_dir_str"]).strip()

        if ws == 0 or wd_str in ("静穏", "ｶﾙﾑ") or pd.isna(row["wd"]):
            shapes.append(
                dict(
                    type="circle",
                    xref="x", yref="paper",
                    xanchor=dt_val, yanchor=y_paper,
                    xsizemode="pixel", ysizemode="pixel",
                    x0=-4, y0=-4, x1=4, y1=4,
                    line=dict(color="black", width=1.2),
                    fillcolor="rgba(255,255,255,0)",
                )
            )
            continue

        # 風が吹いてくる方向への単位ベクトル (ux, uy) と、北半球で風下に向かって左（時計回り90度）の羽ベクトル (bx, by)
        rad = np.radians(float(row["wd"]))
        ux, uy = np.sin(rad), np.cos(rad)
        bx, by = uy, -ux
        # 羽を風上側へ約20度傾ける
        fx = bx * np.cos(np.radians(20)) + ux * np.sin(np.radians(20))
        fy = by * np.cos(np.radians(20)) + uy * np.sin(np.radians(20))

        # 主軸（スタッフ）
        shapes.append(
            dict(
                type="line",
                xref="x", yref="paper",
                xanchor=dt_val, yanchor=y_paper,
                xsizemode="pixel", ysizemode="pixel",
                x0=0, y0=0,
                x1=round(ux * staff_len, 2), y1=round(uy * staff_len, 2),
                line=dict(color="black", width=1.2),
            )
        )

        # 2.5m/s単位に丸めて旗・長矢羽・短矢羽を配置
        rem = int(round(ws / 2.5))
        n_flags = rem // 10
        rem %= 10
        n_full = rem // 2
        n_half = rem % 2

        pos = staff_len
        for _ in range(n_flags):
            p1x, p1y = ux * pos, uy * pos
            p2x, p2y = ux * (pos - spacing) + fx * barb_len, uy * (pos - spacing) + fy * barb_len
            p3x, p3y = ux * (pos - spacing * 1.6), uy * (pos - spacing * 1.6)
            shapes.append(
                dict(
                    type="path",
                    xref="x", yref="paper",
                    xanchor=dt_val, yanchor=y_paper,
                    xsizemode="pixel", ysizemode="pixel",
                    path=f"M {p1x:.1f},{p1y:.1f} L {p2x:.1f},{p2y:.1f} L {p3x:.1f},{p3y:.1f} Z",
                    fillcolor="black",
                    line=dict(color="black", width=1.0),
                )
            )
            pos -= spacing * 2.0

        for _ in range(n_full):
            sx, sy = ux * pos, uy * pos
            ex, ey = sx + fx * barb_len, sy + fy * barb_len
            shapes.append(
                dict(
                    type="line",
                    xref="x", yref="paper",
                    xanchor=dt_val, yanchor=y_paper,
                    xsizemode="pixel", ysizemode="pixel",
                    x0=round(sx, 1), y0=round(sy, 1),
                    x1=round(ex, 1), y1=round(ey, 1),
                    line=dict(color="black", width=1.2),
                )
            )
            pos -= spacing

        if n_half:
            if n_flags == 0 and n_full == 0:
                pos -= spacing  # 2.5m/s単独時は先端より少し内側に描く（気象庁基準）
            sx, sy = ux * pos, uy * pos
            ex, ey = sx + fx * (barb_len * 0.55), sy + fy * (barb_len * 0.55)
            shapes.append(
                dict(
                    type="line",
                    xref="x", yref="paper",
                    xanchor=dt_val, yanchor=y_paper,
                    xsizemode="pixel", ysizemode="pixel",
                    x0=round(sx, 1), y0=round(sy, 1),
                    x1=round(ex, 1), y1=round(ey, 1),
                    line=dict(color="black", width=1.2),
                )
            )

    return shapes


def create_met_plotly(
    df: pd.DataFrame,
    station: cv4.Station,
    interval: str,
    start_dt: str,
    moisture_mode: str,
    show_gust: bool,
    barb_step: int,
) -> go.Figure:
    df = df.copy()
    df["wd"] = df["wind_dir_str"].astype(str).str.strip().map(WIND_DIR_DICT)
    df["precip_clean"] = pd.to_numeric(df.get("precip"), errors="coerce").fillna(0.0)
    df["temp_clean"] = pd.to_numeric(df.get("temp"), errors="coerce")
    df["rh_clean"] = pd.to_numeric(df.get("rh"), errors="coerce")

    if "dewpoint" in df.columns:
        td_raw = pd.to_numeric(df["dewpoint"], errors="coerce")
        df["td_clean"] = td_raw.fillna(calc_dewpoint(df["temp_clean"], df["rh_clean"]))
    else:
        df["td_clean"] = calc_dewpoint(df["temp_clean"], df["rh_clean"])

    has_pres = False
    pres_label = ""
    if "pres_msl" in df.columns and df["pres_msl"].notna().any():
        df["pres_clean"] = pd.to_numeric(df["pres_msl"], errors="coerce")
        pres_label = "海面気圧 (hPa)"
        has_pres = True
    elif "pres_local" in df.columns and df["pres_local"].notna().any():
        df["pres_clean"] = pd.to_numeric(df["pres_local"], errors="coerce")
        pres_label = "現地気圧 (hPa)"
        has_pres = True

    plot_gust = (interval == "10min") and show_gust and df["gust"].notna().any()

    valid_temp = df[["date", "temp_clean"]].dropna()
    is_coarse = len(valid_temp) >= 2 and valid_temp["date"].diff().median() >= pd.Timedelta(hours=2)
    line_mode = "lines+markers" if is_coarse else "lines"

    fig = go.Figure()

    # 1) 降水量（右第1軸: y2）
    precip_unit = "1時間" if interval == "hourly" else "10分間"
    fig.add_trace(
        go.Bar(
            x=df["date"],
            y=df["precip_clean"],
            name=f"降水量 ({precip_unit} mm)",
            marker_color="rgba(0, 128, 0, 0.75)",
            yaxis="y2",
            hovertemplate="%{y:.1f} mm<extra>降水量</extra>",
        )
    )

    # 2) 気温（左軸: y）
    if not valid_temp.empty:
        fig.add_trace(
            go.Scatter(
                x=valid_temp["date"],
                y=valid_temp["temp_clean"],
                name="気温 (℃)",
                mode=line_mode,
                line=dict(color="red", width=2),
                marker=dict(size=5),
                yaxis="y",
                hovertemplate="%{y:.1f} ℃<extra>気温</extra>",
            )
        )

    # 3) 湿潤要素（露点温度: y または 相対湿度: y2）
    if moisture_mode == "dewpoint" and df["td_clean"].notna().any():
        valid_td = df[["date", "td_clean"]].dropna()
        fig.add_trace(
            go.Scatter(
                x=valid_td["date"],
                y=valid_td["td_clean"],
                name="露点温度 (℃)",
                mode=line_mode,
                line=dict(color="darkorange", width=1.6, dash="dash"),
                marker=dict(size=4),
                yaxis="y",
                hovertemplate="%{y:.1f} ℃<extra>露点温度</extra>",
            )
        )
        y1_title = "気温 / 露点温度 (℃)"
        y_min_val = min(valid_temp["temp_clean"].min(), valid_td["td_clean"].min()) if not valid_temp.empty else valid_td["td_clean"].min()
        y_max_val = valid_temp["temp_clean"].max() if not valid_temp.empty else valid_td["td_clean"].max()
    else:
        y1_title = "気温 (℃)"
        y_min_val = valid_temp["temp_clean"].min() if not valid_temp.empty else 0.0
        y_max_val = valid_temp["temp_clean"].max() if not valid_temp.empty else 30.0

    right1_labels = ["降水量 (mm)"]
    right1_color = "green"
    max_r1 = max(df["precip_clean"].max() * 3.0, 10.0)

    if moisture_mode == "rh" and df["rh_clean"].notna().any():
        valid_rh = df[["date", "rh_clean"]].dropna()
        fig.add_trace(
            go.Scatter(
                x=valid_rh["date"],
                y=valid_rh["rh_clean"],
                name="相対湿度 (%)",
                mode=line_mode,
                line=dict(color="teal", width=1.6, dash="dot"),
                marker=dict(size=4),
                yaxis="y2",
                hovertemplate="%{y:.0f} %<extra>相対湿度</extra>",
            )
        )
        right1_labels.append("相対湿度 (%)")
        right1_color = "teal"
        max_r1 = max(max_r1, 105.0)

    if plot_gust:
        valid_gust = df[["date", "gust"]].dropna()
        fig.add_trace(
            go.Scatter(
                x=valid_gust["date"],
                y=valid_gust["gust"],
                name="最大瞬間風速 (m/s)",
                mode="lines",
                line=dict(color="#1f77b4", width=1.5, dash="dash"),
                yaxis="y2",
                hovertemplate="%{y:.1f} m/s<extra>最大瞬間風速</extra>",
            )
        )
        right1_labels.append("最大瞬間風速 (m/s)")
        right1_color = "#1f77b4"
        max_r1 = max(max_r1, valid_gust["gust"].max() * 1.15)

    # 4) 気圧（右第2軸: y3）
    if has_pres:
        valid_pres = df[["date", "pres_clean"]].dropna()
        fig.add_trace(
            go.Scatter(
                x=valid_pres["date"],
                y=valid_pres["pres_clean"],
                name=pres_label,
                mode=line_mode,
                line=dict(color="purple", width=1.8, dash="dashdot"),
                marker=dict(size=4),
                yaxis="y3",
                hovertemplate="%{y:.1f} hPa<extra>" + pres_label + "</extra>",
            )
        )
        p_min, p_max = valid_pres["pres_clean"].min(), valid_pres["pres_clean"].max()
        p_span = max(p_max - p_min, 4.0)
        y3_range = [p_min - p_span * 0.2, p_max + p_span * 0.35]
    else:
        y3_range = [980, 1030]

    # 5) ホバー用風向・風速情報（非表示トレースで統一ホバーに値を載せる）
    valid_wind = df.dropna(subset=["ws"]).copy()
    if not valid_wind.empty:
        wind_text = [
            f"{str(r['wind_dir_str']).strip()} {r['ws']:.1f} m/s"
            for _, r in valid_wind.iterrows()
        ]
        fig.add_trace(
            go.Scatter(
                x=valid_wind["date"],
                y=[None] * len(valid_wind),
                customdata=wind_text,
                name="風向・風速",
                showlegend=False,
                hovertemplate="%{customdata}<extra>風向・風速</extra>",
            )
        )

    # 6) 矢羽Shape生成
    df_barb = df.dropna(subset=["wd", "ws"]).iloc[::barb_step].copy()
    x_domain_end = 0.91 if has_pres else 1.0
    barb_shapes = _build_plotly_wind_barbs(df_barb, y_paper=0.83, x_end=x_domain_end)
    t_span = max(y_max_val - y_min_val, 5.0)
    y_temp_bottom = float(np.floor(y_min_val - t_span * 0.22))
    y_temp_top = float(np.ceil(y_max_val + t_span * 0.45))

    interval_jp = "毎時" if interval == "hourly" else "10分値"
    fig.update_layout(
        title=dict(
            text=f"{station.place}（{station.pref}）気象要素時系列図 [{interval_jp}] {start_dt[:10]}",
            x=0.5,
            font=dict(size=17),
        ),
        height=540,
        margin=dict(l=65, r=125 if has_pres else 70, t=80, b=55),
        plot_bgcolor="white",
        hovermode="x unified",
        xaxis=dict(
            domain=[0.0, 0.91 if has_pres else 1.0],
            showgrid=True,
            gridcolor="rgba(0,0,0,0.12)",
            tickformat="%m/%d<br>%H:%M",
        ),
        yaxis=dict(
            title=dict(text=y1_title, font=dict(color="red")),
            tickfont=dict(color="red"),
            range=[y_temp_bottom, y_temp_top],
            showgrid=True,
            gridcolor="rgba(0,0,0,0.12)",
        ),
        yaxis2=dict(
            title=dict(text=" / ".join(right1_labels), font=dict(color=right1_color)),
            tickfont=dict(color=right1_color),
            range=[0, float(np.ceil(max_r1))],
            overlaying="y",
            side="right",
            position=0.91 if has_pres else 1.0,
            showgrid=False,
        ),
        yaxis3=dict(
            title=dict(text=pres_label, font=dict(color="purple")),
            tickfont=dict(color="purple"),
            tickformat=".1f",  # 3桁カンマを消して 1015.0 表記に統一
            range=y3_range,
            overlaying="y",
            side="right",
            position=1.0,
            showgrid=False,
        ) if has_pres else dict(visible=False),
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.01,
            xanchor="right",
            x=0.91 if has_pres else 1.0,
            bgcolor="rgba(255,255,255,0.85)",
        ),
        shapes=barb_shapes,
        annotations=[
            dict(
                xref="paper", yref="paper",
                x=0.01, y=0.99,  # y_paper=0.83 との間に十分な余白を確保
                text="風向・風速（気象庁地上基準：長矢羽=5m/s, 短矢羽=2.5m/s, 〇=静穏）",
                showarrow=False,
                font=dict(size=11, color="black"),
            )
        ],
    )
    return fig

# ==============================================================================
# Streamlit UI（サイドバー & メイン画面）
# ==============================================================================
st.title("🌦️ 気象要素時系列ビューア")

catalog = get_station_catalog()
pref_list = list(catalog.keys())

with st.sidebar:
    st.header("1. 地点・期間設定")

    default_pref_idx = pref_list.index("宮城県") if "宮城県" in pref_list else 0
    selected_pref = st.selectbox("都道府県 / 振興局", pref_list, index=default_pref_idx)

    places = catalog[selected_pref]
    default_place_idx = places.index("仙台") if "仙台" in places else 0
    selected_place = st.selectbox("地点名", places, index=default_place_idx)

    interval = st.radio(
        "表示間隔",
        options=["10min", "hourly"],
        format_func=lambda x: "10分値" if x == "10min" else "毎時",
        index=1,
    )

    # サイドバーの date_input 部分
    MIN_DATE = datetime.date(1950, 1, 1)
    def_start_ts, def_end_ts = get_default_period()

    col_d1, col_t1 = st.columns([1.4, 1])
    with col_d1:
        start_date = st.date_input("開始日", value=def_start_ts.date(),
        min_value=MIN_DATE)
    with col_t1:
        start_hour = st.selectbox("開始時", [f"{h:02d}:00" for h in range(24)], index=def_start_ts.hour)

    col_d2, col_t2 = st.columns([1.4, 1])
    with col_d2:
        end_date = st.date_input("終了日", value=def_end_ts.date(),
        min_value=MIN_DATE)
    with col_t2:
        end_hour = st.selectbox("終了時", [f"{h:02d}:00" for h in range(24)], index=def_end_ts.hour)

    st.divider()
    st.header("2. 描画オプション")

    plot_engine = st.radio(
        "描画エンジン",
        options=["Matplotlib", "Plotly"],
        format_func=lambda x: "Matplotlib（静止画・資料向け）" if x == "Matplotlib" else "Plotly（拡大・数値確認向け）",
        index=0,
    )

    moisture_mode = st.radio(
        "湿潤要素の表示",
        options=["dewpoint", "rh"],
        format_func=lambda x: "露点温度 (℃) [推奨・左軸]" if x == "dewpoint" else "相対湿度 (%) [右軸]",
        index=0,
    )

    show_gust = st.checkbox(
        "最大瞬間風速を表示 (10分値のみ)",
        value=True,
        disabled=(interval != "10min"),
    )

    default_step = 3 if interval == "10min" else 1
    barb_step = st.slider("矢羽の間引き間隔（プロット毎）", min_value=1, max_value=12, value=default_step)

    if IS_LOCAL_STORAGE:
        save_cache = st.checkbox("新規取得したデータをローカル保存", value=True)
    else:
        save_cache = False
        st.caption("☁️ クラウド環境（一時メモリキャッシュ動作）")

    run_btn = st.button("グラフを描画", type="primary", use_container_width=True)

# 実行処理
start_dt_str = f"{start_date} {start_hour}:00"
end_dt_str = f"{end_date} {end_hour}:00"

if pd.to_datetime(start_dt_str) >= pd.to_datetime(end_dt_str):
    st.error("終了日時は開始日時より後に設定してください。")
    st.stop()

station = cv4.get_station(
    pref=selected_pref,
    place=selected_place,
    amd_list_path=AMD_CSV_PATH,
)
if station is None:
    st.error(f"地点情報が見つかりませんでした: {selected_pref} {selected_place}")
    st.stop()

try:
    with st.spinner("データを読み込み中..."):
        df = load_met_data_st(
            station=station,
            interval=interval,
            start_dt=start_dt_str,
            end_dt=end_dt_str,
            save_cache=save_cache,
        )

    if df.empty:
        st.warning("指定された期間のデータが見つかりませんでした。")
        st.stop()

    b_str = f"b{int(station.block):05d}"
    base_fname = f"{b_str}_{station.place}_{interval}_{start_date}"
    csv_bytes = df.drop(columns=["date"], errors="ignore").to_csv(index=False).encode("utf-8-sig")

    if plot_engine == "Matplotlib":
        fig = create_met_figure(
            df=df,
            station=station,
            interval=interval,
            start_dt=start_dt_str,
            moisture_mode=moisture_mode,
            show_gust=show_gust,
            barb_step=barb_step,
        )

        st.pyplot(fig, use_container_width=True)

        buf_png = io.BytesIO()
        fig.savefig(buf_png, format="png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        c1, c2, _ = st.columns([1, 1, 2])
        with c1:
            st.download_button(
                label="📥 グラフ画像を保存 (PNG)",
                data=buf_png.getvalue(),
                file_name=f"{base_fname}.png",
                mime="image/png",
                use_container_width=True,
            )
        with c2:
            st.download_button(
                label="📄 抽出データを保存 (CSV)",
                data=csv_bytes,
                file_name=f"{base_fname}.csv",
                mime="text/csv",
                use_container_width=True,
            )
    else:
        fig_plotly = create_met_plotly(
            df=df,
            station=station,
            interval=interval,
            start_dt=start_dt_str,
            moisture_mode=moisture_mode,
            show_gust=show_gust,
            barb_step=barb_step,
        )

        plotly_config = {
            "toImageButtonOptions": {
                "format": "png",
                "filename": base_fname,
                "scale": 3,
            },
            "displaylogo": False,
        }
        st.plotly_chart(fig_plotly, use_container_width=True, config=plotly_config)

        c1, _ = st.columns([1, 3])
        with c1:
            st.download_button(
                label="📄 抽出データを保存 (CSV)",
                data=csv_bytes,
                file_name=f"{base_fname}.csv",
                mime="text/csv",
                use_container_width=True,
            )

    with st.expander("抽出データプレビュー"):
        st.dataframe(df.drop(columns=["date"], errors="ignore"), use_container_width=True)

except FileNotFoundError as e:
    st.error(f"ローカルファイルが見つかりません: {e}")
except Exception as e:
    st.exception(e)