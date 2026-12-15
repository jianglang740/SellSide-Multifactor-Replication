# -*- coding: utf-8 -*-
"""实证论文的批量分析：单因子检验 + 多因子合成 + 稳健性。

数据：直接读 paper_data（行情数据 + 各因子目录的 fct_df.parquet），不落中间面板。

输出（本目录）：
  结果/单因子汇总.csv
  结果/单因子年度IC.csv
  结果/月度IC矩阵.csv
  结果/组合汇总.csv
  结果/组合权重.csv
  结果/组合稳健性.csv
  结果/因子相关矩阵.csv
  图片/*.png

运行：
  cd 实证分析论文 && /opt/anaconda3/bin/python paper_analysis.py
"""
import importlib.util
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from scipy.optimize import minimize

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import paper_data as pdta  # noqa: E402

FRAME_PATH = os.path.join(HERE, 'fct_backtest改进版.py')
spec = importlib.util.spec_from_file_location('frame', FRAME_PATH)
frame = importlib.util.module_from_spec(spec)
spec.loader.exec_module(frame)

OUT = os.path.join(HERE, '结果')
FIG = os.path.join(HERE, '图片')
os.makedirs(OUT, exist_ok=True)
os.makedirs(FIG, exist_ok=True)

plt.rcParams['font.sans-serif'] = ['Arial Unicode MS', 'PingFang SC', 'SimHei']
plt.rcParams['axes.unicode_minus'] = False

FACTORS = pdta.FACTOR_COLS
LABELS = pdta.FACTOR_LABELS
Q = 10
REB = 'monthly'
MIN_HIST = 12          # 合成权重至少用 12 个月历史
RIDGE = 1e-6
MAX_W = 0.25           # 约束优化的单因子权重上限


def log(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------
# 1. 数据与预处理
# ---------------------------------------------------------------------------
log('读取行情与因子数据 ...')
price = pdta.load_price_panel()
fct = pdta.load_factor_panel()

price_bt = price[['close_adj', 'mkt_cap', 'industry']].copy()
eligible = frame.preprocess_data(price)
merged = pd.concat([eligible, fct], axis=1, join='inner').sort_index()
merged = frame.preprocess_factors(merged, FACTORS)
log(f'预处理后面板: {merged.shape}, '
    f'{merged.index.get_level_values(0).min().date()} ~ '
    f'{merged.index.get_level_values(0).max().date()}')

# 完整行情的复权价矩阵（收益不受 ST/次新过滤影响）
price_aligned = pd.pivot_table(price['close_adj'].reset_index(),
                               index='trade_date', columns='code', values='close_adj')
all_dates = price_aligned.index
reb_all = frame.build_rebalance_dates(all_dates, 'monthly')

# 月末调仓：T 日因子 -> T+1 日买入 -> 下一个月末 T+1 日卖出（与框架口径一致）
pos = all_dates.get_indexer(reb_all)
ok = (pos >= 0) & (pos + 1 < len(all_dates))
R = pd.DatetimeIndex(reb_all[ok])
entry = all_dates[pos[ok] + 1]
ret = pd.DataFrame(
    price_aligned.loc[entry[1:]].to_numpy(dtype=float) /
    price_aligned.loc[entry[:-1]].to_numpy(dtype=float) - 1,
    index=R[:-1], columns=price_aligned.columns)
log(f'月末收益面板: {ret.shape} ({ret.index.min().date()} ~ {ret.index.max().date()})')

# 因子面板只到 2025-12；价格面板多出的 2026 年月份没有因子截面，必须从 IC/合成中剔除
factor_dates = set(merged.index.get_level_values(0).unique())
ic_dates = pd.DatetimeIndex([d for d in ret.index if d in factor_dates])
ret_ic = ret.loc[ic_dates]
log(f'可用于 IC 的月末截面: {len(ic_dates)} '
    f'({ic_dates.min().date()} ~ {ic_dates.max().date()})')

# 月度 IC 矩阵：因子（月末标准分）与次月收益的 Spearman 秩相关
log('计算 15 个因子的月度 IC 矩阵 ...')
ic = {}
for col in FACTORS:
    vals = []
    for d in ic_dates:
        z = merged.xs(d, level=0)[col]
        r = ret_ic.loc[d]
        pair = pd.concat([z, r], axis=1).dropna()
        vals.append(stats.spearmanr(pair.iloc[:, 0], pair.iloc[:, 1]).correlation
                    if len(pair) > 20 else np.nan)
    ic[col] = vals
ic = pd.DataFrame(ic, index=ic_dates)
ic.to_csv(os.path.join(OUT, '月度IC矩阵.csv'), encoding='utf-8-sig')
log(f'  IC 矩阵: {ic.shape}, 平均非空 {ic.notna().mean().mean():.3f}')

# 因子月度截面秩相关（逐月计算，再按因子对忽略 NaN 取平均）
log('计算因子截面相关矩阵 ...')
corr_list = []
for d in ic_dates:
    sub = merged.xs(d, level=0)[FACTORS].dropna()
    if len(sub) > 100:
        corr_list.append(sub.rank().corr())
if corr_list:
    factor_corr = pd.concat(corr_list).groupby(level=0).mean()
else:
    factor_corr = pd.DataFrame(np.nan, index=FACTORS + [], columns=FACTORS)
factor_corr = factor_corr.reindex(index=FACTORS, columns=FACTORS)
factor_corr.index = [LABELS[c] for c in factor_corr.index]
factor_corr.columns = [LABELS[c] for c in factor_corr.columns]
factor_corr.to_csv(os.path.join(OUT, '因子相关矩阵.csv'), encoding='utf-8-sig')


# ---------------------------------------------------------------------------
# 2. 单因子检验（原始 + 市值/行业中性化）
# ---------------------------------------------------------------------------
def _grs_p(metrics, model):
    return metrics.get('grs', {}).get(model, {}).get('p_value', np.nan)


single_rows = []
year_ic_rows = []
stored = {}
log('\n开始 15 个单因子检验 ...')
for idx, col in enumerate(FACTORS, 1):
    label = LABELS[col]
    log(f'[{idx:02d}/{len(FACTORS)}] {label} ({col})')
    res, ctx = frame.factor_analysis(merged[col], price_bt, periods=(1,),
                                     quantiles=Q, rebalance=REB)
    perf = frame.analyze_factor_performance(
        res, neutralize='mktcap_industry', quantiles=Q,
        price_aligned=ctx['price_aligned'], reb_dates=ctx['reb_dates'],
        market_returns=ctx['market_returns'], rebalance=REB)
    if 1 not in perf:
        log('   无有效结果，跳过')
        continue
    tmp = os.path.join('/tmp', f'_sf_{col}.xlsx')
    summ = frame.generate_summary_statistics(
        perf, 'mktcap_industry', REB, (1,), output_path=tmp)
    if os.path.exists(tmp):
        os.remove(tmp)
    if len(summ) == 0:
        continue
    row = summ.iloc[0].to_dict()
    raw = perf[1]['metrics']
    neut = perf[1].get('neutralized', {})
    raw_ls = frame.calculate_portfolio_metrics(raw.get('ls_series', pd.Series(dtype=float)), 21)
    neut_ls = frame.calculate_portfolio_metrics(
        neut.get('ls_series', pd.Series(dtype=float)), 21) if neut else {}
    row.update({
        '因子': label,
        '列名': col,
        '原始IC_t_NW': raw.get('ic_t_nw'),
        '原始FM_t_NW': raw.get('fm', {}).get('t_nw'),
        '原始多空_t_NW': raw.get('ls_t_nw'),
        '原始多空年化': raw_ls.get('年化收益率'),
        '原始多空夏普': raw_ls.get('夏普比率'),
        '原始多空最大回撤': raw_ls.get('最大回撤'),
        '中性化IC_t_NW': neut.get('ic_t_nw') if neut else np.nan,
        '中性化FM_t_NW': neut.get('fm', {}).get('t_nw') if neut else np.nan,
        '中性化多空_t_NW': neut.get('ls_t_nw') if neut else np.nan,
        '中性化多空年化': neut_ls.get('年化收益率'),
        '中性化多空夏普': neut_ls.get('夏普比率'),
        '中性化多空最大回撤': neut_ls.get('最大回撤'),
        '原始GRS_p(市场)': _grs_p(raw, 'market'),
        '原始GRS_p(多空)': _grs_p(raw, 'ls'),
        '原始GRS_p(市场+多空)': _grs_p(raw, 'market_ls'),
        '中性化GRS_p(市场)': _grs_p(neut, 'market') if neut else np.nan,
        '中性化GRS_p(多空)': _grs_p(neut, 'ls') if neut else np.nan,
        '中性化GRS_p(市场+多空)': _grs_p(neut, 'market_ls') if neut else np.nan,
    })
    single_rows.append(row)

    # 年度 IC（原始与中性化）
    for kind, m in (('原始', raw), ('中性化', neut)):
        if not m:
            continue
        ser = m.get('ic_series')
        if ser is None or len(ser) == 0:
            continue
        for year, v in ser.groupby(ser.index.year).mean().items():
            year_ic_rows.append({'因子': label, '类型': kind,
                                 '年份': int(year), 'IC均值': v})
    # 只保留作图/复核需要的序列
    stored[col] = {
        'label': label,
        'ic_raw': raw.get('ic_series'),
        'ic_neut': neut.get('ic_series') if neut else None,
        'ls_raw': raw.get('ls_series'),
        'q_raw': raw.get('returns_pivot'),
        'ls_neut': neut.get('ls_series') if neut else None,
    }
    # 释放大的截面数据
    perf[1].pop('data', None)

single = pd.DataFrame(single_rows)
single.to_csv(os.path.join(OUT, '单因子汇总.csv'), index=False, encoding='utf-8-sig')
year_ic = pd.DataFrame(year_ic_rows)
year_ic.to_csv(os.path.join(OUT, '单因子年度IC.csv'), index=False, encoding='utf-8-sig')
log(f'单因子完成: {single.shape}')


# ---------------------------------------------------------------------------
# 3. 多因子合成
# ---------------------------------------------------------------------------
def weights_ic(hist):
    """方向调整后的 |平均 IC| 权重（历史只用 t 之前）。"""
    mu = hist.mean().fillna(0.0)
    sign = pd.Series(np.where(mu >= 0, 1.0, -1.0), index=mu.index)
    w = mu.abs()
    if w.sum() <= 0:
        w = pd.Series(1.0 / len(w), index=w.index)
    else:
        w = w / w.sum()
    return w, sign, mu


def weights_equal(hist):
    sign = pd.Series(np.where(hist.mean().fillna(0.0) >= 0, 1.0, -1.0), index=hist.columns)
    w = pd.Series(1.0 / len(hist.columns), index=hist.columns)
    return w, sign, hist.mean().fillna(0.0)


def weights_opt(hist):
    """在 sum(w)=1, 0<=w<=MAX_W 下最大化组合 ICIR。

    方向调整后组合 IC = w'·|mu|；方差 = w' D Σ D w，D=diag(sign(mu))。
    """
    w0, sign, mu = weights_ic(hist)
    hist_f = hist.fillna(0.0)
    Sigma = hist_f.cov().fillna(0.0).to_numpy()
    S = Sigma * np.outer(sign.to_numpy(), sign.to_numpy())
    S = S + RIDGE * np.eye(len(sign))
    mu_abs = mu.abs().to_numpy()

    def obj(w):
        var = float(w @ S @ w)
        return -(float(w @ mu_abs)) / np.sqrt(max(var, RIDGE))

    cons = [{'type': 'eq', 'fun': lambda w: w.sum() - 1.0}]
    bounds = [(0.0, MAX_W)] * len(mu_abs)
    best = None
    for x0 in (w0.to_numpy(), np.full(len(mu_abs), 1.0 / len(mu_abs))):
        try:
            r = minimize(obj, x0, method='SLSQP', bounds=bounds,
                         constraints=cons, options={'maxiter': 300, 'ftol': 1e-10})
            if r.success and (best is None or r.fun < best.fun):
                best = r
        except Exception:
            pass
    if best is None or not np.isfinite(best.fun):
        return w0, sign, mu
    w = pd.Series(np.clip(best.x, 0, MAX_W), index=mu.index)
    if w.sum() <= 0:
        return w0, sign, mu
    return w / w.sum(), sign, mu


WEIGHT_FUNCS = {'等权打分': weights_equal, 'IC加权': weights_ic, '约束优化': weights_opt}


def build_composite(method):
    """滚动外样本合成：每月末用 t 之前的历史 IC 估权重，作用于 t 月因子截面。"""
    fn = WEIGHT_FUNCS[method]
    pieces, weight_rows = [], []
    for i in range(MIN_HIST, len(ic_dates)):
        d = ic_dates[i]
        hist = ic.iloc[:i].dropna(axis=1, how='all')
        # 仅在全部 15 列都有历史时使用（确保权重可解释）
        if len(hist) < MIN_HIST:
            continue
        w, sign, mu = fn(hist)
        z = merged.xs(d, level=0)[FACTORS]
        s = (z * sign).dot(w)
        s = s.dropna()
        if len(s) == 0:
            continue
        pieces.append(pd.DataFrame({'trade_date': d, 'code': s.index, 'factor': s.to_numpy()}))
        weight_rows.append({'日期': d, **{LABELS[c]: w[c] for c in FACTORS}})
    if not pieces:
        return None, None
    comp = pd.concat(pieces, ignore_index=True).set_index(['trade_date', 'code'])['factor']
    comp = comp.sort_index()
    wh = pd.DataFrame(weight_rows).set_index('日期')
    return comp, wh


def composite_metrics(name, comp):
    res, ctx = frame.factor_analysis(comp, price_bt, periods=(1,), quantiles=Q, rebalance=REB)
    perf = frame.analyze_factor_performance(
        res, neutralize=None, quantiles=Q,
        price_aligned=ctx['price_aligned'], reb_dates=ctx['reb_dates'],
        market_returns=ctx['market_returns'], rebalance=REB)
    if 1 not in perf:
        return None, None, None
    m = perf[1]['metrics']
    fm = m['fm']
    q = m['returns_pivot']
    ls = m['ls_series']
    direction = frame.determine_factor_direction(perf, None)[1]
    tq = direction.get('target_quantile')
    if tq is None:
        target_group = '—'
        target = pd.Series(dtype=float)
    else:
        target_group = ('Top组' if tq == q.columns.max() else 'Bottom组') + f'(Q{int(tq)})'
        target = q[tq].dropna() if tq in q.columns else pd.Series(dtype=float)
    port_ls = frame.calculate_portfolio_metrics(ls, 21)
    port_tg = frame.calculate_portfolio_metrics(target, 21)
    # 换手率：按合成因子每个月末的 Q1/Q10 名单变化计算（多空两端平均）
    turnover = np.nan
    try:
        tops, bottoms = {}, {}
        for d, sub in comp.groupby(level=0):
            q = pd.qcut(sub.rank(method='first'), Q, labels=False, duplicates='drop') + 1
            codes = sub.index.get_level_values(1)
            # 注意：q 的索引是 (trade_date, code) MultiIndex，必须用值构造，
            # 否则 pd.Series(q, index=codes) 会按索引对齐成全 NaN，换手率被算成 100%
            by_code = pd.Series(np.asarray(q), index=codes)
            tops[d] = set(by_code[by_code == by_code.max()].index)
            bottoms[d] = set(by_code[by_code == by_code.min()].index)
        ds = sorted(tops)
        tv = []
        for a, b in zip(ds[:-1], ds[1:]):
            ta = 1 - len(tops[a] & tops[b]) / max(len(tops[b]), 1)
            tb = 1 - len(bottoms[a] & bottoms[b]) / max(len(bottoms[b]), 1)
            tv.append((ta + tb) / 2)
        turnover = float(np.mean(tv)) if tv else np.nan
    except Exception as e:
        log(f'   换手率计算失败: {e}')
    row = {
        '组合': name,
        '方向': direction['direction'],
        '目标组': target_group,
        'IC': m['ic'], 'ICIR': m['ic_ir'],
        'IC_t_NW': m['ic_t_nw'],
        'FM斜率(BP)': fm['slope_bp'], 'FM_t_NW': fm['t_nw'],
        '多空累计': m['long_short_return'],
        '多空年化': port_ls.get('年化收益率'),
        '多空夏普': port_ls.get('夏普比率'),
        '多空最大回撤': port_ls.get('最大回撤'),
        '多空_t_NW': m['ls_t_nw'],
        '目标组年化': port_tg.get('年化收益率'),
        '目标组夏普': port_tg.get('夏普比率'),
        '目标组最大回撤': port_tg.get('最大回撤'),
        'GRS_p(市场)': _grs_p(m, 'market'),
        'GRS_p(多空)': _grs_p(m, 'ls'),
        'GRS_p(市场+多空)': _grs_p(m, 'market_ls'),
        '月度换手率': turnover,
    }
    return row, perf, m


log('\n构建三种多因子合成 ...')
comp_rows, comp_weights = [], {}
comp_perf = {}
for method in WEIGHT_FUNCS:
    log(f'  {method} ...')
    comp, wh = build_composite(method)
    if comp is None:
        log('   无有效样本')
        continue
    row, perf, m = composite_metrics(method, comp)
    if row is None:
        continue
    comp_rows.append(row)
    comp_weights[method] = wh
    comp_perf[method] = {'perf': perf, 'metrics': m, 'comp': comp}
    log(f'   IC={row["IC"]:.4f}, ICIR={row["ICIR"]:.3f}, '
        f'多空年化={row["多空年化"]:.2%}, 换手={row["月度换手率"]:.1%}')
    perf[1].pop('data', None)   # 释放截面数据

comp_df = pd.DataFrame(comp_rows)
comp_df.to_csv(os.path.join(OUT, '组合汇总.csv'), index=False, encoding='utf-8-sig')
if comp_weights:
    pd.concat({k: v for k, v in comp_weights.items()}, names=['组合']).to_csv(
        os.path.join(OUT, '组合权重.csv'), encoding='utf-8-sig')


# ---------------------------------------------------------------------------
# 4. 稳健性：分时段、交易成本
# ---------------------------------------------------------------------------
log('\n稳健性检验 ...')
rob_rows = []
for method, obj in comp_perf.items():
    m = obj['metrics']
    ls = m['ls_series']
    ic_s = m['ic_series']
    for label, lo, hi in (('2022-2023', '2022-01-01', '2023-12-31'),
                          ('2024-2025', '2024-01-01', '2025-12-31')):
        sub_ls = ls[(ls.index >= lo) & (ls.index <= hi)]
        sub_ic = ic_s[(ic_s.index >= lo) & (ic_s.index <= hi)]
        port = frame.calculate_portfolio_metrics(sub_ls, 21)
        rob_rows.append({
            '组合': method, '时段': label,
            'IC': sub_ic.mean() if len(sub_ic) else np.nan,
            'ICIR': sub_ic.mean() / sub_ic.std() if len(sub_ic) > 1 and sub_ic.std() > 0 else np.nan,
            '多空年化': port.get('年化收益率'),
            '多空夏普': port.get('夏普比率'),
            '多空最大回撤': port.get('最大回撤'),
            '月数': len(sub_ls),
        })
    # 交易成本（单边 0.1% / 0.2%）
    turnover = comp_df.loc[comp_df['组合'] == method, '月度换手率']
    to = float(turnover.iloc[0]) if len(turnover) else np.nan
    for cost in (0.001, 0.002):
        net = ls - cost * 2 * to
        port = frame.calculate_portfolio_metrics(net, 21)
        rob_rows.append({
            '组合': method, '时段': f'全样本-成本{cost:.1%}',
            'IC': np.nan, 'ICIR': np.nan,
            '多空年化': port.get('年化收益率'),
            '多空夏普': port.get('夏普比率'),
            '多空最大回撤': port.get('最大回撤'),
            '月数': len(net),
        })
rob = pd.DataFrame(rob_rows)
rob.to_csv(os.path.join(OUT, '组合稳健性.csv'), index=False, encoding='utf-8-sig')


# ---------------------------------------------------------------------------
# 5. 图
# ---------------------------------------------------------------------------
def savefig(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    log(f'  图: {name}')


log('\n绘图 ...')
# 5.1 单因子 IC（原始 vs 中性化）
if len(single):
    s = single.set_index('因子')
    x = np.arange(len(s))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    ax.bar(x - 0.2, s['原始IC'].astype(float), 0.4, label='原始', color='#8aa9d6')
    ax.bar(x + 0.2, s['中性化IC'].astype(float), 0.4, label='市值+行业中性化', color='#c0504d')
    ax.axhline(0, color='#555', lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(s.index, rotation=35, ha='right', fontsize=9)
    ax.set_ylabel('Rank IC')
    ax.legend(fontsize=9)
    ax.set_title('15 个因子的月度 Rank IC', fontsize=12)
    savefig(fig, '因子IC对比.png')

# 5.2 因子相关热力图
fig, ax = plt.subplots(figsize=(8.2, 7.2))
im = ax.imshow(factor_corr.to_numpy(), cmap='RdBu_r', vmin=-1, vmax=1)
ax.set_xticks(range(len(factor_corr)))
ax.set_yticks(range(len(factor_corr)))
ax.set_xticklabels(factor_corr.columns, rotation=45, ha='right', fontsize=8)
ax.set_yticklabels(factor_corr.index, fontsize=8)
for i in range(len(factor_corr)):
    for j in range(len(factor_corr)):
        ax.text(j, i, f'{factor_corr.iloc[i, j]:.2f}', ha='center', va='center',
                fontsize=5.5, color='black' if abs(factor_corr.iloc[i, j]) < 0.5 else 'white')
fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
ax.set_title('因子月度截面秩相关（各月平均）', fontsize=12)
savefig(fig, '因子相关热力图.png')

# 5.3 组合多空累计净值
fig, ax = plt.subplots(figsize=(9, 4.6))
for method, obj in comp_perf.items():
    ls = obj['metrics']['ls_series']
    nv = (1 + ls).cumprod()
    ax.plot(nv.index, nv.values, lw=1.6, label=method)
ax.axhline(1, color='#999', lw=0.8, ls='--')
ax.set_ylabel('累计净值')
ax.set_title('多因子合成：多空组合累计净值（外样本）', fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
savefig(fig, '组合多空净值.png')

# 5.4 组合 IC 时序
fig, ax = plt.subplots(figsize=(9, 4.2))
for method, obj in comp_perf.items():
    s = obj['metrics']['ic_series']
    ax.plot(s.index, s.values, marker='o', ms=2.5, lw=1, label=method, alpha=0.85)
ax.axhline(0, color='#999', lw=0.8)
ax.set_ylabel('Rank IC')
ax.set_title('多因子合成：月度 Rank IC', fontsize=12)
ax.legend(fontsize=9)
ax.grid(alpha=0.25)
savefig(fig, '组合IC时序.png')

# 5.5 最优组合的十分组净值
if comp_perf:
    best_method = comp_df.sort_values('多空年化', ascending=False).iloc[0]['组合']
    q = comp_perf[best_method]['metrics']['returns_pivot']
    qn = (1 + q).cumprod()
    fig, ax = plt.subplots(figsize=(9, 4.8))
    for c in qn.columns:
        end = c in (min(qn.columns), max(qn.columns))
        ax.plot(qn.index, qn[c], lw=2.0 if end else 1.0,
                label=f'Q{int(c)}', alpha=1.0 if end else 0.6)
    ax.set_ylabel('累计净值')
    ax.set_title(f'{best_method}：十分组累计净值', fontsize=12)
    ax.legend(fontsize=7, ncol=5)
    ax.grid(alpha=0.25)
    savefig(fig, '组合十分组净值.png')

log('\n完成。结果目录: %s' % OUT)
if len(single):
    cols = [c for c in ['因子', '原始IC', '中性化IC', '原始FM_t_NW', '中性化FM_t_NW',
                        '原始多空年化', '中性化多空年化',
                        '原始GRS_p(市场)', '中性化GRS_p(市场)'] if c in single.columns]
    log(single[cols].to_string(index=False))
else:
    log('（单因子结果为空）')
log('\n组合结果:')
log(comp_df.to_string(index=False) if len(comp_df) else '（组合结果为空）')
