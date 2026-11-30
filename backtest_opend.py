"""
SPY买点指标（RSI · BOLL · KDJ 星级共振 + 60日均线首次回踩钻石）
基于富途 OpenD 历史日线数据的回测验证脚本
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd
from futu import AuType, KLType, OpenQuoteContext, RET_OK


# 默认测试标的：美股核心指数 ETF + 龙头个股 + 港股代表标的
DEFAULT_TICKERS = [
    ("US.SPY", "标普500 ETF"),
    ("US.QQQ", "纳指100 ETF"),
    ("US.AAPL", "苹果"),
    ("US.NVDA", "英伟达"),
    ("US.TSLA", "特斯拉"),
    ("HK.02800", "盈富基金"),
    ("HK.00700", "腾讯控股"),
]


@dataclass
class IndicatorParams:
    rsi_len: int = 14
    rsi_limit: float = 20.0
    bb_len: int = 20
    bb_mult: float = 2.0
    kdj_len: int = 9
    k_smooth: int = 3
    d_smooth: int = 3
    j_limit: float = 0.0
    near_pct: float = 0.4
    reset_pct: float = 3.0


def fetch_daily_kline(
    ctx: OpenQuoteContext,
    code: str,
    start: str = "2016-01-01",
    end: str = "2026-11-30",
) -> pd.DataFrame:
    """分页拉取前复权日线 K 线数据。"""
    frames: list[pd.DataFrame] = []
    page_req_key = None

    while True:
        ret, data, page_req_key = ctx.request_history_kline(
            code=code,
            start=start,
            end=end,
            ktype=KLType.K_DAY,
            autype=AuType.QFQ,
            max_count=1000,
            page_req_key=page_req_key,
        )
        if ret != RET_OK:
            raise RuntimeError(f"{code} 拉取失败: {data}")
        if data is not None and not data.empty:
            frames.append(data)
        if page_req_key is None:
            break

    if not frames:
        return pd.DataFrame()

    df = pd.concat(frames, ignore_index=True)
    df = df.drop_duplicates(subset=["time_key"]).sort_values("time_key").reset_index(drop=True)
    return df


def wilder_rsi(close: pd.Series, length: int = 14) -> pd.Series:
    """与 TradingView ta.rsi() 一致的 Wilder RMA 算法。"""
    n = len(close)
    out = np.full(n, np.nan, dtype=float)
    if n <= length:
        return pd.Series(out, index=close.index)

    diff = close.diff().to_numpy(dtype=float)
    gains = np.where(diff > 0, diff, 0.0)
    losses = np.where(diff < 0, -diff, 0.0)

    avg_gain = np.mean(gains[1 : length + 1])
    avg_loss = np.mean(losses[1 : length + 1])

    def calc_rsi(ag: float, al: float) -> float:
        if al == 0.0:
            return 100.0 if ag > 0.0 else 50.0
        if ag == 0.0:
            return 0.0
        rs = ag / al
        return 100.0 - 100.0 / (1.0 + rs)

    out[length] = calc_rsi(avg_gain, avg_loss)
    for i in range(length + 1, n):
        avg_gain = (avg_gain * (length - 1) + gains[i]) / length
        avg_loss = (avg_loss * (length - 1) + losses[i]) / length
        out[i] = calc_rsi(avg_gain, avg_loss)

    return pd.Series(out, index=close.index)


def compute_signals(df: pd.DataFrame, p: IndicatorParams) -> pd.DataFrame:
    """严格复刻 Pine Script v6 指标逻辑（星级共振 + 60日均线首次回踩钻石）。"""
    df = df.copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)

    # 1. RSI
    df["rsi"] = wilder_rsi(close, p.rsi_len)

    # 2. BOLL（TradingView ta.stdev 使用总体标准差 ddof=0）
    df["basis"] = close.rolling(p.bb_len).mean()
    df["stdev"] = close.rolling(p.bb_len).std(ddof=0)
    df["lower"] = df["basis"] - p.bb_mult * df["stdev"]

    # 3. 国内经典 KDJ（初值 50，递归 SMA(X, N, 1)）
    hhv = high.rolling(p.kdj_len).max()
    llv = low.rolling(p.kdj_len).min()
    k_arr = np.full(len(df), np.nan, dtype=float)
    d_arr = np.full(len(df), np.nan, dtype=float)
    j_arr = np.full(len(df), np.nan, dtype=float)

    k_val = 50.0
    d_val = 50.0
    for i in range(p.kdj_len - 1, len(df)):
        hi = hhv.iloc[i]
        lo = llv.iloc[i]
        c = close.iloc[i]
        rsv = 100.0 * (c - lo) / (hi - lo) if hi > lo else 50.0
        k_val = (k_val * (p.k_smooth - 1) + rsv) / p.k_smooth
        d_val = (d_val * (p.d_smooth - 1) + k_val) / p.d_smooth
        k_arr[i] = k_val
        d_arr[i] = d_val
        j_arr[i] = 3.0 * k_val - 2.0 * d_val

    df["k"] = k_arr
    df["d"] = d_arr
    df["j"] = j_arr

    ready = df["rsi"].notna() & df["lower"].notna() & df["j"].notna()
    df["rsi_hit"] = ready & (df["rsi"] < p.rsi_limit)
    df["kdj_hit"] = ready & (df["j"] < p.j_limit)
    df["boll_hit"] = ready & (low <= df["lower"])
    df["stars"] = (
        df["rsi_hit"].astype(int)
        + df["kdj_hit"].astype(int)
        + df["boll_hit"].astype(int)
    )

    # 均线与趋势划分（MA20 > MA60 视为多头/上升趋势，否则为空头/下跌趋势）
    df["ma20"] = close.rolling(20).mean()
    df["ma60"] = close.rolling(60).mean()
    df["uptrend"] = df["ma20"] > df["ma60"]

    # 4. 60日均线首次回踩钻石
    near_top = df["ma60"] * (1.0 + p.near_pct / 100.0)
    near_bottom = df["ma60"] * (1.0 - p.near_pct / 100.0)
    reset_top = df["ma60"] * (1.0 + max(p.reset_pct, p.near_pct + 0.1) / 100.0)

    armed = False
    diamond = np.zeros(len(df), dtype=bool)
    for i in range(1, len(df)):
        if pd.isna(df["ma60"].iloc[i]) or pd.isna(near_top.iloc[i - 1]):
            continue
        lo_i = low.iloc[i]
        hi_i = high.iloc[i]
        c_i = close.iloc[i]
        c_prev = close.iloc[i - 1]
        nt_i = near_top.iloc[i]
        nt_prev = near_top.iloc[i - 1]
        nb_i = near_bottom.iloc[i]
        rt_i = reset_top.iloc[i]

        if armed and lo_i <= nt_i:
            diamond[i] = (c_prev > nt_prev) and (lo_i < c_prev) and (hi_i >= nb_i)
            armed = False
        elif (not armed) and (lo_i > nt_i) and (c_i >= rt_i):
            armed = True

    df["diamond"] = diamond

    # 未来 N 日收益率（以信号当根收盘价买入）
    for horizon in (1, 3, 5, 10):
        df[f"ret_{horizon}d"] = (close.shift(-horizon) / close - 1.0) * 100.0
    df["max_bounce_1d"] = (high.shift(-1) / close - 1.0) * 100.0

    return df


def summarize_mask(df: pd.DataFrame, mask: pd.Series) -> dict[str, Optional[float]]:
    sub = df.loc[mask].dropna(subset=["ret_1d"])
    cnt = len(sub)
    if cnt == 0:
        return {"count": 0}
    res: dict[str, Optional[float]] = {
        "count": cnt,
        "win_1d": float((sub["ret_1d"] > 0).mean() * 100.0),
        "avg_1d": float(sub["ret_1d"].mean()),
        "bounce_1d_gt0": float((sub["max_bounce_1d"] > 0).mean() * 100.0),
    }
    for h in (3, 5, 10):
        s_h = sub[f"ret_{h}d"].dropna()
        res[f"win_{h}d"] = float((s_h > 0).mean() * 100.0) if len(s_h) else math.nan
        res[f"avg_{h}d"] = float(s_h.mean()) if len(s_h) else math.nan
    return res


def fmt_stat(stat: dict[str, Optional[float]]) -> str:
    if stat["count"] == 0:
        return "次数=0"
    return (
        f"次数={stat['count']:3d} | "
        f"次日收涨胜率={stat['win_1d']:5.1f}% (均收益={stat['avg_1d']:+5.2f}%, 盘中反弹率={stat['bounce_1d_gt0']:5.1f}%) | "
        f"3日胜率={stat['win_3d']:5.1f}% (均{stat['avg_3d']:+5.2f}%) | "
        f"5日胜率={stat['win_5d']:5.1f}% (均{stat['avg_5d']:+5.2f}%)"
    )


def main() -> None:
    params = IndicatorParams()
    ctx = OpenQuoteContext(host="127.0.0.1", port=11111)
    try:
        for code, name in DEFAULT_TICKERS:
            print("=" * 100)
            try:
                raw = fetch_daily_kline(ctx, code)
            except Exception as exc:
                print(f"[{code} {name}] 拉取跳过: {exc}")
                continue

            if raw.empty:
                print(f"[{code} {name}] 无数据")
                continue

            df = compute_signals(raw, params)
            date_min = df["time_key"].iloc[0][:10]
            date_max = df["time_key"].iloc[-1][:10]
            print(f"[{code} {name}] 区间: {date_min} ~ {date_max}（共 {len(df)} 根日K）")

            for s in (1, 2, 3):
                print(f"  {s}星全部    : {fmt_stat(summarize_mask(df, df['stars'] == s))}")

            print(
                f"  1星(上升趋势): {fmt_stat(summarize_mask(df, (df['stars'] == 1) & df['uptrend']))}"
            )
            print(
                f"  1星(下跌趋势): {fmt_stat(summarize_mask(df, (df['stars'] == 1) & (~df['uptrend'])))}"
            )
            print(
                f"  >=2星(下跌趋势): {fmt_stat(summarize_mask(df, (df['stars'] >= 2) & (~df['uptrend'])))}"
            )
            print(f"  60日钻石   : {fmt_stat(summarize_mask(df, df['diamond']))}")

            three_star_dates = df.loc[df["stars"] == 3, ["time_key", "close", "rsi", "j", "ret_1d", "ret_5d"]]
            if not three_star_dates.empty:
                print("  [三星出现明细]:")
                for _, row in three_star_dates.iterrows():
                    r1 = f"{row['ret_1d']:+.2f}%" if pd.notna(row["ret_1d"]) else "N/A"
                    r5 = f"{row['ret_5d']:+.2f}%" if pd.notna(row["ret_5d"]) else "N/A"
                    print(
                        f"    - {row['time_key'][:10]} | 收盘={row['close']:.2f} | RSI={row['rsi']:.1f} J={row['j']:.1f} | T+1={r1} | T+5={r5}"
                    )
    finally:
        ctx.close()


if __name__ == "__main__":
    main()
