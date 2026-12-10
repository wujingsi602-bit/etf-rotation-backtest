"""
Cross-Asset ETF Momentum Rotation Backtest Engine
- Strict t+1 execution (zero look-ahead bias)
- Transaction cost & slippage modeling (default 10 bps one-way)
- In-Sample (2020-2023) vs Out-of-Sample (2024-2026) validation
- Parameter sensitivity grid (Lookback x Rebalance frequency)
"""

from __future__ import annotations

import argparse
import json
import os
import numpy as np
import pandas as pd

ETF_UNIVERSE = {
    "510300.SH": {"name": "沪深300ETF", "role": "risky"},
    "159915.SZ": {"name": "创业板ETF", "role": "risky"},
    "513180.SH": {"name": "恒生科技ETF", "role": "risky"},
    "513100.SH": {"name": "纳指100ETF", "role": "risky"},
    "518880.SH": {"name": "黄金ETF", "role": "risky"},
    "511010.SH": {"name": "国债ETF(防御)", "role": "defensive"},
}


def generate_demo_prices(csv_path: str) -> pd.DataFrame:
    """Generate realistic multi-regime daily ETF close prices (2020-01-02 to 2026-11-30)."""
    rng = np.random.default_rng(2026)
    dates = pd.bdate_range("2020-01-02", "2026-11-30")
    n = len(dates)

    # Regime-aware annualized drift & vol parameters roughly reflecting 2020-2026 cross-asset cycles
    params = {
        "510300.SH": [(2020, 0.16, 0.22), (2021, -0.04, 0.19), (2022, -0.20, 0.21), (2023, -0.10, 0.16), (2024, 0.15, 0.22), (2025, 0.09, 0.18), (2026, 0.10, 0.17)],
        "159915.SZ": [(2020, 0.45, 0.30), (2021, 0.11, 0.28), (2022, -0.27, 0.30), (2023, -0.16, 0.24), (2024, 0.14, 0.31), (2025, 0.16, 0.26), (2026, 0.12, 0.25)],
        "513180.SH": [(2020, 0.35, 0.32), (2021, -0.28, 0.34), (2022, -0.24, 0.40), (2023, -0.08, 0.30), (2024, 0.19, 0.33), (2025, 0.18, 0.28), (2026, 0.14, 0.26)],
        "513100.SH": [(2020, 0.36, 0.28), (2021, 0.25, 0.19), (2022, -0.26, 0.29), (2023, 0.42, 0.20), (2024, 0.26, 0.19), (2025, 0.17, 0.20), (2026, 0.15, 0.18)],
        "518880.SH": [(2020, 0.18, 0.17), (2021, -0.04, 0.14), (2022, 0.08, 0.14), (2023, 0.15, 0.13), (2024, 0.27, 0.16), (2025, 0.14, 0.15), (2026, 0.09, 0.14)],
        "511010.SH": [(y, 0.032, 0.025) for y in range(2020, 2027)],
    }

    # Add modest cross-equity correlation + realistic mild trend persistence (AR(1))
    market_shock = rng.normal(0, 1, size=n)
    data = {}
    for code, yr_list in params.items():
        yr_map = {y: (mu, vol) for y, mu, vol in yr_list}
        rets = np.zeros(n)
        beta = 0.45 if code in ("510300.SH", "159915.SZ", "513180.SH") else (0.25 if code == "513100.SH" else 0.0)
        trend_state = 0.0
        for i, dt in enumerate(dates):
            mu, vol = yr_map[dt.year]
            idio = rng.normal(0, 1)
            z = beta * market_shock[i] + np.sqrt(1 - beta**2) * idio
            trend_state = 0.92 * trend_state + 0.08 * z
            rets[i] = mu / 252.0 + (vol / np.sqrt(252.0)) * (0.72 * z + 0.55 * trend_state)
        prices = 1.0 * np.exp(np.cumsum(rets))
        data[code] = np.round(prices, 4)

    df = pd.DataFrame(data, index=dates)
    df.index.name = "date"
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    df.to_csv(csv_path)
    return df


def fetch_akshare_prices(csv_path: str) -> pd.DataFrame:
    """Live fetcher using akshare Sina ETF history (run locally: python3 -m pip install akshare)."""
    import akshare as ak  # type: ignore

    frames = []
    for full_code in ETF_UNIVERSE:
        code, exch = full_code.split(".")
        sina_sym = f"{exch.lower()}{code}"
        raw = ak.fund_etf_hist_sina(symbol=sina_sym)
        raw["date"] = pd.to_datetime(raw["date"])
        s = raw.set_index("date")["close"].rename(full_code)
        s = s.loc["2020-01-01":]
        frames.append(s)
    df = pd.concat(frames, axis=1).sort_index().ffill().dropna()
    df.index.name = "date"
    os.makedirs(os.path.dirname(os.path.abspath(csv_path)), exist_ok=True)
    df.to_csv(csv_path)
    return df


def run_backtest(
    prices: pd.DataFrame,
    lookback: int = 20,
    rebal_freq: int = 5,
    top_k: int = 1,
    cost_bps: float = 10.0,
) -> dict:
    """Run volatility-adjusted momentum rotation with defensive bond fallback and strict t+1 execution."""
    rets = prices.pct_change().fillna(0.0)
    risky_cols = [c for c, m in ETF_UNIVERSE.items() if m["role"] == "risky"]
    def_col = [c for c, m in ETF_UNIVERSE.items() if m["role"] == "defensive"][0]

    # Signal at day t close: N-day return / N-day realized vol
    mom_ret = prices[risky_cols].pct_change(lookback)
    mom_vol = rets[risky_cols].rolling(lookback).std() * np.sqrt(252.0)
    score = mom_ret / mom_vol.replace(0, np.nan)

    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    trades = []

    current_w = pd.Series(0.0, index=prices.columns)
    current_w[def_col] = 1.0

    # Rebalance every `rebal_freq` days starting after `lookback`
    for i in range(lookback, len(prices) - 1):
        if (i - lookback) % rebal_freq == 0:
            day_scores = score.iloc[i].dropna()
            day_rets = mom_ret.iloc[i].dropna()
            # Filter to positive absolute momentum
            eligible = day_scores[day_rets > 0].sort_values(ascending=False)

            new_w = pd.Series(0.0, index=prices.columns)
            if len(eligible) == 0:
                new_w[def_col] = 1.0
                picked = [def_col]
            else:
                picked = eligible.head(top_k).index.tolist()
                for c in picked:
                    new_w[c] = 1.0 / len(picked)

            turnover = float(np.abs(new_w - current_w).sum() / 2.0)
            if turnover > 0:
                trades.append({
                    "signal_date": prices.index[i].strftime("%Y-%m-%d"),
                    "exec_date": prices.index[i + 1].strftime("%Y-%m-%d"),
                    "holding": ", ".join(ETF_UNIVERSE[c]["name"] for c in picked),
                    "turnover_pct": round(turnover * 100, 1),
                })
            current_w = new_w

        # Strict t+1 execution: signal on day i applies to day i+1 return
        weights.iloc[i + 1] = current_w

    # Daily portfolio gross & net return
    gross_ret = (weights * rets).sum(axis=1)
    daily_turnover = weights.diff().abs().sum(axis=1).fillna(0.0) / 2.0
    # Round-trip cost applied per unit of one-way turnover * 2 * cost_bps?
    # Standard: turnover = 1.0 means 100% sell + 100% buy -> 2 * cost_bps drag
    cost_drag = daily_turnover * (2.0 * cost_bps / 10000.0)
    net_ret = gross_ret - cost_drag

    # Slice from lookback+1 onwards
    valid_idx = prices.index[lookback + 1 :]
    net_ret = net_ret.loc[valid_idx]
    gross_ret = gross_ret.loc[valid_idx]
    bm_ew_ret = rets.loc[valid_idx, risky_cols].mean(axis=1)
    bm_300_ret = rets.loc[valid_idx, "510300.SH"]

    return {
        "net_ret": net_ret,
        "gross_ret": gross_ret,
        "cost_drag": cost_drag.loc[valid_idx],
        "bm_ew_ret": bm_ew_ret,
        "bm_300_ret": bm_300_ret,
        "weights": weights.loc[valid_idx],
        "trades": trades,
    }


def calc_metrics(r: pd.Series, rf: float = 0.02) -> dict:
    """Compute standard institutional quant performance metrics."""
    if len(r) < 10:
        return {}
    nav = (1.0 + r).cumprod()
    n_years = len(r) / 252.0
    cagr = float(nav.iloc[-1] ** (1.0 / n_years) - 1.0)
    ann_vol = float(r.std() * np.sqrt(252.0))
    sharpe = float((cagr - rf) / ann_vol) if ann_vol > 0 else 0.0

    downside = r[r < 0]
    down_vol = float(downside.std() * np.sqrt(252.0)) if len(downside) > 0 else 1e-6
    sortino = float((cagr - rf) / down_vol)

    dd = nav / nav.cummax() - 1.0
    max_dd = float(dd.min())
    calmar = float(cagr / abs(max_dd)) if max_dd < 0 else 0.0

    monthly = (1.0 + r).resample("ME").prod() - 1.0
    win_rate = float((monthly > 0).mean())

    return {
        "total_return_pct": round((nav.iloc[-1] - 1.0) * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "ann_vol_pct": round(ann_vol * 100, 2),
        "sharpe": round(sharpe, 2),
        "sortino": round(sortino, 2),
        "calmar": round(calmar, 2),
        "max_dd_pct": round(max_dd * 100, 2),
        "monthly_win_rate_pct": round(win_rate * 100, 1),
    }


def build_html_report(bt: dict, prices: pd.DataFrame, out_html: str) -> None:
    net_ret = bt["net_ret"]
    bm_ew = bt["bm_ew_ret"]
    bm_300 = bt["bm_300_ret"]

    # Full, In-Sample (<=2023), Out-of-Sample (>=2024)
    is_mask = net_ret.index.year <= 2023
    oos_mask = net_ret.index.year >= 2024

    summary = {
        "full": {"strategy": calc_metrics(net_ret), "ew": calc_metrics(bm_ew), "hs300": calc_metrics(bm_300)},
        "is": {"strategy": calc_metrics(net_ret[is_mask]), "ew": calc_metrics(bm_ew[is_mask]), "hs300": calc_metrics(bm_300[is_mask])},
        "oos": {"strategy": calc_metrics(net_ret[oos_mask]), "ew": calc_metrics(bm_ew[oos_mask]), "hs300": calc_metrics(bm_300[oos_mask])},
    }

    # Annual breakdown
    annual = []
    for yr in sorted(net_ret.index.year.unique()):
        m = net_ret.index.year == yr
        s_y = calc_metrics(net_ret[m])
        e_y = calc_metrics(bm_ew[m])
        h_y = calc_metrics(bm_300[m])
        annual.append({
            "year": int(yr),
            "strat_ret": round(float(((1 + net_ret[m]).prod() - 1) * 100), 2),
            "ew_ret": round(float(((1 + bm_ew[m]).prod() - 1) * 100), 2),
            "hs300_ret": round(float(((1 + bm_300[m]).prod() - 1) * 100), 2),
            "strat_mdd": s_y["max_dd_pct"],
            "sample": "样本内 (IS)" if yr <= 2023 else "样本外 (OOS)",
        })

    # Weekly sampled NAV & Drawdown curves for crisp SVG
    nav_s = (1.0 + net_ret).cumprod()
    nav_e = (1.0 + bm_ew).cumprod()
    nav_h = (1.0 + bm_300).cumprod()
    dd_s = (nav_s / nav_s.cummax() - 1.0) * 100

    sample_idx = nav_s.index[::5]
    if nav_s.index[-1] not in sample_idx:
        sample_idx = sample_idx.append(nav_s.index[-1:])

    curves = {
        "dates": [d.strftime("%Y-%m-%d") for d in sample_idx],
        "strat": [round(float(nav_s.loc[d]), 4) for d in sample_idx],
        "ew": [round(float(nav_e.loc[d]), 4) for d in sample_idx],
        "hs300": [round(float(nav_h.loc[d]), 4) for d in sample_idx],
        "dd": [round(float(dd_s.loc[d]), 2) for d in sample_idx],
    }

    # Parameter sensitivity heatmap (Lookback x Rebalance)
    lookbacks = [10, 15, 20, 30, 60]
    rebals = [5, 10, 20]
    grid = []
    for lb in lookbacks:
        row_cells = []
        for rb in rebals:
            g_bt = run_backtest(prices, lookback=lb, rebal_freq=rb, top_k=1, cost_bps=10.0)
            g_m = calc_metrics(g_bt["net_ret"])
            row_cells.append({"lb": lb, "rb": rb, "sharpe": g_m["sharpe"], "cagr": g_m["cagr_pct"], "mdd": g_m["max_dd_pct"]})
        grid.append(row_cells)

    # Holdings allocation share
    w_share = (bt["weights"].mean() * 100).round(1).to_dict()
    holdings_share = [{"name": ETF_UNIVERSE[k]["name"], "code": k, "pct": v} for k, v in w_share.items()]

    avg_annual_turnover = round(float(bt["cost_drag"].sum() / (2 * 10 / 10000) / (len(net_ret) / 252.0) * 100), 1)
    total_cost_drag_pct = round(float(bt["cost_drag"].sum() * 100), 2)

    payload = {
        "summary": summary,
        "annual": annual,
        "curves": curves,
        "grid": grid,
        "lookbacks": lookbacks,
        "rebals": rebals,
        "holdings": holdings_share,
        "recent_trades": bt["trades"][-10:][::-1],
        "meta": {
            "start": net_ret.index[0].strftime("%Y-%m-%d"),
            "end": net_ret.index[-1].strftime("%Y-%m-%d"),
            "days": len(net_ret),
            "cost_bps": 10,
            "avg_annual_turnover_pct": avg_annual_turnover,
            "total_cost_drag_pct": total_cost_drag_pct,
        },
    }

    html = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>跨资产 ETF 动量轮动量化回测报告</title>
<style>
  :root { --navy:#1b365d; --teal:#0d9488; --coral:#dc2626; --bg:#f4f6f9; --card:#fff; --border:#e2e8f0; --text:#1e293b; --muted:#64748b; }
  * { box-sizing:border-box; margin:0; padding:0; }
  body { font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); padding:20px; line-height:1.5; }
  .wrap { max-width:1320px; margin:0 auto; }
  .header { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:12px; margin-bottom:16px; }
  h1 { font-size:22px; color:var(--navy); }
  .sub { font-size:13px; color:var(--muted); margin-top:2px; }
  .tabs { display:flex; gap:8px; }
  .tab { padding:7px 14px; border-radius:6px; border:1px solid var(--border); background:#fff; font-size:13px; cursor:pointer; font-weight:600; color:var(--muted); }
  .tab.active { background:var(--navy); color:#fff; border-color:var(--navy); }
  .kpi-grid { display:grid; grid-template-columns:repeat(5,1fr); gap:12px; margin-bottom:16px; }
  .card { background:var(--card); border:1px solid var(--border); border-radius:10px; padding:16px 18px; box-shadow:0 1px 2px rgba(15,23,42,.04); }
  .k-lbl { font-size:12px; color:var(--muted); font-weight:600; }
  .k-val { font-size:24px; font-weight:700; color:var(--navy); margin:5px 0 3px; }
  .k-sub { font-size:12px; color:var(--muted); }
  .pos { color:var(--teal); font-weight:600; }
  .neg { color:var(--coral); font-weight:600; }
  .grid-2 { display:grid; grid-template-columns:1.6fr 1fr; gap:16px; margin-bottom:16px; }
  .grid-2-eq { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-bottom:16px; }
  .c-title { font-size:15px; font-weight:700; color:var(--navy); margin-bottom:10px; display:flex; justify-content:space-between; align-items:center; }
  .c-sub { font-size:12px; color:var(--muted); font-weight:400; }
  table { width:100%; border-collapse:collapse; font-size:13px; }
  th { text-align:left; padding:8px; border-bottom:2px solid var(--border); color:var(--muted); font-size:12px; }
  td { padding:8px; border-bottom:1px solid #f1f5f9; }
  .pill { padding:2px 8px; border-radius:99px; font-size:11px; font-weight:600; background:#e0f2fe; color:#0369a1; }
  .pill-oos { background:#dcfce7; color:#15803d; }
  .heat { text-align:center; font-weight:600; border-radius:4px; }
  .spec-box { background:#f8fafc; border-left:4px solid var(--navy); padding:12px 16px; border-radius:6px; margin-bottom:16px; font-size:13px; color:#334155; }
  @media(max-width:960px){ .kpi-grid{grid-template-columns:repeat(2,1fr);} .grid-2,.grid-2-eq{grid-template-columns:1fr;} }
</style>
</head>
<body>
<div class="wrap">
  <div class="header">
    <div>
      <h1>跨资产 ETF 波动率调整动量轮动回测报告</h1>
      <p class="sub" id="meta-line"></p>
    </div>
    <div class="tabs">
      <button class="tab active" data-period="full">全样本 (2020–2026)</button>
      <button class="tab" data-period="is">样本内 (2020–2023)</button>
      <button class="tab" data-period="oos">样本外 (2024–2026)</button>
    </div>
  </div>

  <div class="spec-box">
    <strong>策略规则（无未来函数 + 真实摩擦成本）：</strong> 每 5 个交易日收盘计算过去 20 日「收益率 / 年化波动率」风险调整动量得分，严格于 <strong>T+1 日执行调仓</strong>，单边扣除 <strong>10 bps</strong>（双边 0.20%）交易费与滑点；当全部风险资产 20 日动量为负时，自动切入<strong>国债 ETF (511010.SH)</strong> 避险。
  </div>

  <div class="kpi-grid">
    <div class="card"><div class="k-lbl">年化收益率 (CAGR)</div><div class="k-val" id="m-cagr">-</div><div class="k-sub" id="m-cagr-bm">-</div></div>
    <div class="card"><div class="k-lbl">夏普比率 (Sharpe)</div><div class="k-val" id="m-sharpe">-</div><div class="k-sub" id="m-sharpe-bm">-</div></div>
    <div class="card"><div class="k-lbl">最大回撤 (Max DD)</div><div class="k-val" id="m-mdd">-</div><div class="k-sub" id="m-mdd-bm">-</div></div>
    <div class="card"><div class="k-lbl">卡玛比率 (Calmar)</div><div class="k-val" id="m-calmar">-</div><div class="k-sub" id="m-sortino">-</div></div>
    <div class="card"><div class="k-lbl">月度胜率 / 换手</div><div class="k-val" id="m-win">-</div><div class="k-sub" id="m-turn">-</div></div>
  </div>

  <div class="grid-2">
    <div class="card">
      <div class="c-title"><span>累计净值曲线（扣费后）</span><span class="c-sub">深蓝：轮动策略 ｜ 青色：等权基准 ｜ 灰虚线：沪深300</span></div>
      <svg id="nav-svg" viewBox="0 0 760 280" width="100%" height="280"></svg>
      <div class="c-title" style="margin-top:10px;"><span>动态回撤曲线 (%)</span><span class="c-sub">全样本水下回撤轨迹</span></div>
      <svg id="dd-svg" viewBox="0 0 760 130" width="100%" height="130"></svg>
    </div>
    <div class="card">
      <div class="c-title"><span>参数敏感性热力图（夏普比率）</span><span class="c-sub">回看周期 N × 调仓频率 K（验证无过拟合）</span></div>
      <table id="heat-tbl" style="margin-bottom:18px;"></table>
      <div class="c-title"><span>全样本资产持仓时间占比</span><span class="c-sub">包含国债防御切换</span></div>
      <div id="hold-bars"></div>
    </div>
  </div>

  <div class="grid-2-eq">
    <div class="card">
      <div class="c-title"><span>分年度绩效对比（样本内 vs 样本外）</span></div>
      <table><thead><tr><th>年份</th><th>阶段</th><th>策略(扣费后)</th><th>等权基准</th><th>沪深300</th><th>策略最大回撤</th></tr></thead><tbody id="yr-tbody"></tbody></table>
    </div>
    <div class="card">
      <div class="c-title"><span>近期调仓信号与执行记录（T+1 执行）</span></div>
      <table><thead><tr><th>信号日 (T)</th><th>执行日 (T+1)</th><th>调仓目标</th><th>单边换手</th></tr></thead><tbody id="tr-tbody"></tbody></table>
    </div>
  </div>
</div>

<script>
const D = __PAYLOAD__;
document.getElementById("meta-line").textContent =
  `回测区间：${D.meta.start} 至 ${D.meta.end}（${D.meta.days} 个交易日）｜ 单边费率+滑点：${D.meta.cost_bps} bps ｜ 年均单边换手：${D.meta.avg_annual_turnover_pct}% ｜ 累计费用损耗：-${D.meta.total_cost_drag_pct}%`;

function renderKPIs(period) {
  const s = D.summary[period].strategy;
  const e = D.summary[period].ew;
  const h = D.summary[period].hs300;
  document.getElementById("m-cagr").textContent = s.cagr_pct + "%";
  document.getElementById("m-cagr-bm").innerHTML = `等权 ${e.cagr_pct}% ｜ 沪深300 ${h.cagr_pct}%`;
  document.getElementById("m-sharpe").textContent = s.sharpe.toFixed(2);
  document.getElementById("m-sharpe-bm").textContent = `等权 ${e.sharpe.toFixed(2)} ｜ 沪深300 ${h.sharpe.toFixed(2)}`;
  document.getElementById("m-mdd").textContent = s.max_dd_pct + "%";
  document.getElementById("m-mdd-bm").textContent = `等权 ${e.max_dd_pct}% ｜ 沪深300 ${h.max_dd_pct}%`;
  document.getElementById("m-calmar").textContent = s.calmar.toFixed(2);
  document.getElementById("m-sortino").textContent = `Sortino 比率: ${s.sortino.toFixed(2)}`;
  document.getElementById("m-win").textContent = s.monthly_win_rate_pct + "%";
  document.getElementById("m-turn").textContent = `年化波动率 ${s.ann_vol_pct}%`;
}

document.querySelectorAll(".tab").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".tab").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    renderKPIs(btn.dataset.period);
  });
});
renderKPIs("full");

// NAV SVG
(function() {
  const svg = document.getElementById("nav-svg");
  const W=760, H=280, pL=48, pR=16, pT=14, pB=28;
  const cw=W-pL-pR, ch=H-pT-pB;
  const all = [...D.curves.strat, ...D.curves.ew, ...D.curves.hs300];
  const minV = Math.min(...all)*0.95, maxV = Math.max(...all)*1.05;
  const n = D.curves.dates.length;
  const x = i => pL + (i/(n-1))*cw;
  const y = v => pT + ch - ((v-minV)/(maxV-minV))*ch;
  let out = "";
  for (let i=0; i<=4; i++) {
    const val = minV + (maxV-minV)*i/4;
    const yy = y(val);
    out += `<line x1="${pL}" y1="${yy}" x2="${W-pR}" y2="${yy}" stroke="#e2e8f0" stroke-dasharray="3,3"/>`;
    out += `<text x="${pL-6}" y="${yy+4}" text-anchor="end" font-size="11" fill="#64748b">${val.toFixed(2)}</text>`;
  }
  const oosIdx = D.curves.dates.findIndex(d => d >= "2024-01-01");
  if (oosIdx > 0) {
    const ox = x(oosIdx);
    out += `<line x1="${ox}" y1="${pT}" x2="${ox}" y2="${H-pB}" stroke="#94a3b8" stroke-dasharray="4,4"/>`;
    out += `<text x="${ox+5}" y="${pT+12}" font-size="11" fill="#475569">样本外起点 (2024)</text>`;
  }
  const pathFor = (arr, col, dash="") => {
    const pts = arr.map((v,i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
    return `<polyline fill="none" stroke="${col}" stroke-width="2" ${dash} points="${pts}"/>`;
  };
  out += pathFor(D.curves.hs300, "#94a3b8", 'stroke-dasharray="4,3"');
  out += pathFor(D.curves.ew, "#0d9488", "");
  out += pathFor(D.curves.strat, "#1b365d", "");
  [0, Math.floor(n/3), Math.floor(2*n/3), n-1].forEach(i => {
    out += `<text x="${x(i)}" y="${H-8}" text-anchor="middle" font-size="11" fill="#64748b">${D.curves.dates[i].slice(0,7)}</text>`;
  });
  svg.innerHTML = out;
})();

// Drawdown SVG
(function() {
  const svg = document.getElementById("dd-svg");
  const W=760, H=130, pL=48, pR=16, pT=8, pB=18;
  const cw=W-pL-pR, ch=H-pT-pB;
  const minD = Math.min(...D.curves.dd, -5);
  const n = D.curves.dd.length;
  const x = i => pL + (i/(n-1))*cw;
  const y = v => pT + ((0 - v)/(0 - minD))*ch;
  let out = `<line x1="${pL}" y1="${pT}" x2="${W-pR}" y2="${pT}" stroke="#cbd5e1"/>`;
  out += `<text x="${pL-6}" y="${pT+8}" text-anchor="end" font-size="10" fill="#64748b">0%</text>`;
  out += `<text x="${pL-6}" y="${H-pB}" text-anchor="end" font-size="10" fill="#dc2626">${minD.toFixed(0)}%</text>`;
  const pts = D.curves.dd.map((v,i) => `${x(i).toFixed(1)},${y(v).toFixed(1)}`).join(" ");
  out += `<polygon fill="rgba(220,38,38,0.18)" points="${x(0)},${pT} ${pts} ${x(n-1)},${pT}"/>`;
  out += `<polyline fill="none" stroke="#dc2626" stroke-width="1.5" points="${pts}"/>`;
  svg.innerHTML = out;
})();

// Heatmap
(function() {
  let h = `<thead><tr><th>回看 \\ 调仓</th>${D.rebals.map(r=>`<th style="text-align:center;">每 ${r} 日</th>`).join("")}</tr></thead><tbody>`;
  D.grid.forEach(row => {
    h += `<tr><td><strong>${row[0].lb} 日</strong></td>`;
    row.forEach(c => {
      const alpha = Math.min(0.85, Math.max(0.15, (c.sharpe) / 1.5));
      const bg = c.sharpe >= 0.8 ? `rgba(13,148,136,${alpha*0.45})` : `rgba(220,38,38,0.12)`;
      h += `<td class="heat" style="background:${bg}">${c.sharpe.toFixed(2)}<br><span style="font-size:10px;color:#475569;font-weight:400;">${c.cagr}% / ${c.mdd}%</span></td>`;
    });
    h += "</tr>";
  });
  document.getElementById("heat-tbl").innerHTML = h + "</tbody>";
})();

// Holdings bars
document.getElementById("hold-bars").innerHTML = D.holdings.sort((a,b)=>b.pct-a.pct).map(x => `
  <div style="margin-bottom:8px;">
    <div style="display:flex;justify-content:space-between;font-size:12px;margin-bottom:2px;"><span>${x.name} (${x.code})</span><strong>${x.pct}%</strong></div>
    <div style="height:8px;background:#e2e8f0;border-radius:99px;overflow:hidden;"><div style="height:100%;width:${x.pct}%;background:#1b365d;"></div></div>
  </div>
`).join("");

// Annual table
document.getElementById("yr-tbody").innerHTML = D.annual.map(a => `
  <tr>
    <td><strong>${a.year}</strong></td>
    <td><span class="pill ${a.sample.includes("OOS") ? "pill-oos" : ""}">${a.sample}</span></td>
    <td class="${a.strat_ret>=0?"pos":"neg"}">${a.strat_ret>=0?"+":""}${a.strat_ret}%</td>
    <td>${a.ew_ret>=0?"+":""}${a.ew_ret}%</td>
    <td>${a.hs300_ret>=0?"+":""}${a.hs300_ret}%</td>
    <td class="neg">${a.strat_mdd}%</td>
  </tr>
`).join("");

// Recent trades
document.getElementById("tr-tbody").innerHTML = D.recent_trades.map(t => `
  <tr><td>${t.signal_date}</td><td>${t.exec_date}</td><td><strong>${t.holding}</strong></td><td>${t.turnover_pct}%</td></tr>
`).join("");
</script>
</body>
</html>
"""
    html = html.replace("__PAYLOAD__", json.dumps(payload, ensure_ascii=False))
    os.makedirs(os.path.dirname(os.path.abspath(out_html)), exist_ok=True)
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["demo", "live"], default="demo")
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(base_dir, "data", "etf_prices.csv")
    out_html = os.path.join(base_dir, "output", "etf_backtest_report.html")

    prices = fetch_akshare_prices(csv_path) if args.mode == "live" else generate_demo_prices(csv_path)
    bt = run_backtest(prices, lookback=20, rebal_freq=5, top_k=1, cost_bps=10.0)
    build_html_report(bt, prices, out_html)

    m_full = calc_metrics(bt["net_ret"])
    m_oos = calc_metrics(bt["net_ret"][bt["net_ret"].index.year >= 2024])
    print("ETF Rotation Backtest Complete:")
    print("  Full Sample (2020-2026):", m_full)
    print("  Out-of-Sample (2024-2026):", m_oos)
    print("  Report:", out_html)


if __name__ == "__main__":
    main()
