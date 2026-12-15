# -*- coding: utf-8 -*-
"""论文分析的数据入口：直接读取仓库现有数据，不落任何中间面板文件。

保持仓库原有数据组织：
  行情数据/daily/year=YYYY.parquet                （ts_code 口径）
  行情数据/basic/dim_instrument.parquet            （行业）
  方正金工高频量价因子复现/因子资产/{因子}因子/fct_df.parquet
                                                  （index=(trade_date, ts_code)）

改进版框架内部统一用 code 作为股票列名；本模块只在返回的内存面板里
把 ts_code 重命名为 code，不复制、不改写原始数据。
"""
import os

import pandas as pd
import pyarrow.compute as pc
import pyarrow.dataset as ds

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DAILY = os.path.join(ROOT, '行情数据', 'daily')
INST = os.path.join(ROOT, '行情数据', 'basic', 'dim_instrument.parquet')
FZ = os.path.join(ROOT, '方正金工高频量价因子复现', '因子资产')

START = '2021-01-01'
END = '2026-04-01'          # 延到 2026-04，保证 2025-12 月末因子能算出 2026-01 次月收益

# 复合因子列 -> (因子目录, 中文名)
FACTORS = {
    'fct_sdmx': ('适度冒险因子', '适度冒险'),
    'fct_wqd': ('完整潮汐因子', '完整潮汐'),
    'fct_ypgf': ('勇攀高峰因子', '勇攀高峰'),
    'fct_team_coin': ('球队硬币因子', '球队硬币'),
    'fct_yun_kai_wu_san': ('云开雾散因子', '云开雾散'),
    'fct_fmph': ('飞蛾扑火因子', '飞蛾扑火'),
    'fct_sxzh': ('水中行舟因子', '水中行舟'),
    'fct_huayin': ('花隐林间因子', '花隐林间'),
    'fct_dzej': ('待著而救因子', '待著而救'),
    'fct_dkby': ('多空博弈因子', '多空博弈'),
    'fct_xty': ('协同效应因子', '协同效应'),
    'fct_ysrt': ('一视同仁因子', '一视同仁'),
    'fct_jjxj': ('激流勇进因子', '激流勇进'),
    'fct_anliu': ('暗流涌动因子', '暗流涌动'),
    'fct_dscs': ('滴水穿石因子', '滴水穿石'),
}

FACTOR_COLS = list(FACTORS)
FACTOR_LABELS = {col: label for col, (_, label) in FACTORS.items()}
LABEL_TO_COL = {label: col for col, label in FACTOR_LABELS.items()}


def load_price_panel(start=START, end=END, verbose=True):
    """日频面板，index=(trade_date, code)。

    列：close_adj, is_st, trade_days, mkt_cap, industry
    - close_adj = close × adj_factor（后复权）
    - trade_days = listed_days（上市交易日数）
    - mkt_cap = circ_mv（流通市值，万元；只用于加权/中性化，量纲不影响）
    - industry 来自 dim_instrument（源数据原始行业）
    """
    table = ds.dataset(DAILY, format='parquet')
    flt = ((pc.field('trade_date') >= pd.Timestamp(start).to_pydatetime()) &
           (pc.field('trade_date') < pd.Timestamp(end).to_pydatetime()))
    cols = ['trade_date', 'ts_code', 'close', 'adj_factor', 'is_st',
            'listed_days', 'circ_mv']
    df = table.to_table(columns=cols, filter=flt).to_pandas()
    df['code'] = df['ts_code']
    df['close_adj'] = df['close'] * df['adj_factor']
    df['trade_days'] = df['listed_days']
    df['mkt_cap'] = df['circ_mv']

    inst = pd.read_parquet(INST, columns=['ts_code', 'industry'])
    inst = inst.drop_duplicates('ts_code').rename(columns={'ts_code': 'code'})
    inst['industry'] = inst['industry'].fillna('未知').replace('', '未知')
    df = df.merge(inst, on='code', how='left')
    df['industry'] = df['industry'].fillna('未知').replace('', '未知')

    df = df.set_index(['trade_date', 'code']).sort_index()
    df = df[['close_adj', 'is_st', 'trade_days', 'mkt_cap', 'industry']]
    if verbose:
        print(f'行情面板: {df.shape[0]:,} 行, '
              f'{df.index.get_level_values(0).min().date()} ~ '
              f'{df.index.get_level_values(0).max().date()}, '
              f'{df.index.get_level_values(1).nunique():,} 只')
    return df


def load_factor_panel(verbose=True):
    """15 个复合因子面板，index=(trade_date, code)。"""
    frames = []
    for col, (dirname, _) in FACTORS.items():
        path = os.path.join(FZ, dirname, 'fct_df.parquet')
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        s = pd.read_parquet(path, columns=[col])[col]
        s.name = col
        frames.append(s)
    fct = pd.concat(frames, axis=1).sort_index()
    fct.index = fct.index.set_names(['trade_date', 'code'])
    if verbose:
        print(f'因子面板: {fct.shape[0]:,} 行 × {fct.shape[1]} 列, '
              f'{fct.index.get_level_values(0).min().date()} ~ '
              f'{fct.index.get_level_values(0).max().date()}')
    return fct


if __name__ == '__main__':
    price = load_price_panel()
    fct = load_factor_panel()
    print('\nis_st:', price['is_st'].value_counts().to_dict())
    print('industry 数:', price['industry'].nunique(),
          '| 未知占比: %.2f%%' % (100 * (price['industry'] == '未知').mean()))
    print('\n因子非空占比:')
    print(fct.notna().mean().round(4).to_string())
