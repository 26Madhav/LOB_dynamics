import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass, field
from typing import Tuple, Dict, Optional
import os
import glob
LOBSTER_PRICE_FACTOR = 10000
TICK_SIZE_RAW = 100
SHARE_UNIT = 100
MAX_SIZE_UNITS = 10
MAX_PRICE_LEVELS = 6
TRADING_DAY_START = 34200
TRADING_DAY_END = 57600
TOTAL_TIME_SECONDS = TRADING_DAY_END - TRADING_DAY_START
REGIME_1_SPREAD = 1
REGIME_2_MIN_SPREAD = 2

@dataclass
class LOBData:
    ticker: str
    events: pd.DataFrame
    regime1: pd.DataFrame
    regime2: pd.DataFrame
    total_time: float
    tick_size: int
    summary: dict
    mkt_frac_R1: float = 0.062
    mkt_frac_R2: float = 0.016
TICKER_TO_DIR = {'AAPL': 'LOBSTER_SampleFile_AAPL_2012-06-21_5', 'AMZN': 'LOBSTER_SampleFile_AMZN_2012-06-21_5', 'GOOG': 'LOBSTER_SampleFile_GOOG_2012-06-21_5', 'INTC': 'LOBSTER_SampleFile_INTC_2012-06-21_5', 'MSFT': 'LOBSTER_SampleFile_MSFT_2012-06-21_5'}
DATA_ROOT = Path(__file__).parent.parent / 'data'

def find_lobster_files(ticker: str, data_root: Optional[str]=None) -> Tuple[str, str]:
    root = Path(data_root) if data_root else DATA_ROOT
    subdir = root / TICKER_TO_DIR[ticker.upper()]
    msgs = sorted(subdir.glob(f'*message*.csv'))
    obs = sorted(subdir.glob(f'*orderbook*.csv'))
    if not msgs:
        raise FileNotFoundError(f'No message CSV found for {ticker} in {subdir}')
    if not obs:
        raise FileNotFoundError(f'No orderbook CSV found for {ticker} in {subdir}')
    return (str(msgs[0]), str(obs[0]))

def load_lobster(ticker: str, message_path: Optional[str]=None, orderbook_path: Optional[str]=None, n_levels: int=5, data_root: Optional[str]=None, verbose: bool=True) -> LOBData:
    ticker = ticker.upper()
    if message_path is None or orderbook_path is None:
        message_path, orderbook_path = find_lobster_files(ticker, data_root)
    if verbose:
        print('=' * 60)
        print(f'LOADING LOBSTER DATA — {ticker}')
        print('=' * 60)
        print(f'  Message  : {Path(message_path).name}')
        print(f'  Orderbook: {Path(orderbook_path).name}')
    msg_cols = ['time', 'type', 'order_id', 'size', 'price', 'direction']
    msg = pd.read_csv(message_path, header=None, names=msg_cols)
    ob_cols = []
    for i in range(1, n_levels + 1):
        ob_cols += [f'ask{i}', f'asksz{i}', f'bid{i}', f'bidsz{i}']
    ob = pd.read_csv(orderbook_path, header=None, names=ob_cols)
    if verbose:
        print(f'\n  Raw rows — messages: {len(msg):,}  orderbook: {len(ob):,}')
    assert len(msg) == len(ob), 'FATAL: message/orderbook row count mismatch'
    spread_raw = ob['ask1'] - ob['bid1']
    valid_spread = spread_raw[(spread_raw > 0) & (spread_raw < 1000000000)]
    tick_size = int(valid_spread.min())
    if verbose:
        print(f'  Tick size: {tick_size} units = ${tick_size / LOBSTER_PRICE_FACTOR:.4f}')
    spread_ticks = (spread_raw / tick_size).round().astype(int).clip(lower=0)
    df = msg.copy()
    df['ask1'] = ob['ask1'].values
    df['bid1'] = ob['bid1'].values
    df['asksz1'] = ob['asksz1'].values
    df['bidsz1'] = ob['bidsz1'].values
    df['spread_ticks'] = spread_ticks.values
    df['ask2'] = ob['ask2'].values
    df['bid2'] = ob['bid2'].values
    df['asksz2'] = ob['asksz2'].values
    df['bidsz2'] = ob['bidsz2'].values
    df['size_units'] = (df['size'] / SHARE_UNIT).round().clip(1, MAX_SIZE_UNITS).astype(int)
    df['regime'] = np.where(df['spread_ticks'] == REGIME_1_SPREAD, 1, 2)
    relevant_types = [1, 3, 4]
    df = df[df['type'].isin(relevant_types)].copy().reset_index(drop=True)
    valid_ob = (df['ask1'] > 0) & (df['bid1'] > 0) & (df['ask1'] < 9000000000) & (df['bid1'] > -9000000000) & (df['ask1'] > df['bid1'])
    df = df[valid_ob].copy().reset_index(drop=True)
    if verbose:
        print(f'\n  After type/validity filtering: {len(df):,} events')
        for t in [1, 3, 4]:
            print(f"    type {t}: {(df['type'] == t).sum():>8,}")
    df['rel_level'] = np.nan
    m = (df['type'] == 1) & (df['direction'] == -1)
    df.loc[m, 'rel_level'] = ((df.loc[m, 'price'] - df.loc[m, 'bid1']) / tick_size).round()
    m = (df['type'] == 1) & (df['direction'] == 1)
    df.loc[m, 'rel_level'] = ((df.loc[m, 'ask1'] - df.loc[m, 'price']) / tick_size).round()
    m = (df['type'] == 3) & (df['direction'] == -1)
    df.loc[m, 'rel_level'] = ((df.loc[m, 'price'] - df.loc[m, 'ask1']) / tick_size).round().abs()
    m = (df['type'] == 3) & (df['direction'] == 1)
    df.loc[m, 'rel_level'] = ((df.loc[m, 'bid1'] - df.loc[m, 'price']) / tick_size).round().abs()
    df.loc[df['type'] == 4, 'rel_level'] = 0
    df['rel_level'] = df['rel_level'].fillna(0).clip(0, MAX_PRICE_LEVELS - 1).astype(int)
    conditions = [(df['type'] == 1) & (df['direction'] == 1), (df['type'] == 1) & (df['direction'] == -1), (df['type'] == 3) & (df['direction'] == 1), (df['type'] == 3) & (df['direction'] == -1), df['type'] == 4]
    choices = ['lambda_plus', 'lambda_minus', 'C_plus', 'C_minus', 'market']
    df['event_class'] = np.select(conditions, choices, default='other')
    regime1 = df[df['regime'] == 1].copy().reset_index(drop=True)
    regime2 = df[df['regime'] == 2].copy().reset_index(drop=True)
    n_mkt_R1 = (regime1['event_class'] == 'market').sum()
    n_mkt_R2 = (regime2['event_class'] == 'market').sum()
    mkt_frac_R1 = n_mkt_R1 / len(regime1) if len(regime1) > 0 else 0.062
    mkt_frac_R2 = n_mkt_R2 / len(regime2) if len(regime2) > 0 else 0.016
    summary = _build_summary(df, regime1, regime2, tick_size)
    if verbose:
        _print_summary(summary, ticker)
        print(f'\n  Data-driven market fractions:')
        print(f'    R1: {mkt_frac_R1:.4f}   R2: {mkt_frac_R2:.4f}')
    return LOBData(ticker=ticker, events=df, regime1=regime1, regime2=regime2, total_time=TOTAL_TIME_SECONDS, tick_size=tick_size, summary=summary, mkt_frac_R1=mkt_frac_R1, mkt_frac_R2=mkt_frac_R2)

def _build_summary(df, r1, r2, tick_size) -> dict:

    def regime_stats(data, label):
        n = len(data)
        return {f'{label}_n': n, f'{label}_n_lambda_plus': (data['event_class'] == 'lambda_plus').sum(), f'{label}_n_lambda_minus': (data['event_class'] == 'lambda_minus').sum(), f'{label}_n_C_plus': (data['event_class'] == 'C_plus').sum(), f'{label}_n_C_minus': (data['event_class'] == 'C_minus').sum(), f'{label}_n_market': (data['event_class'] == 'market').sum()}
    s = {'total_events': len(df), 'tick_size': tick_size, 'spread_dist': df['spread_ticks'].value_counts().sort_index().to_dict(), 'regime1_frac': len(r1) / len(df) if len(df) > 0 else 0, 'regime2_frac': len(r2) / len(df) if len(df) > 0 else 0, 'size_dist': df['size_units'].value_counts().sort_index().to_dict()}
    s.update(regime_stats(r1, 'R1'))
    s.update(regime_stats(r2, 'R2'))
    return s

def _print_summary(s, ticker):
    print(f"\n{'=' * 60}")
    print(f'DATA SUMMARY — {ticker}')
    print(f"{'=' * 60}")
    print(f"  Total events        : {s['total_events']:>10,}")
    print(f"  Regime R1 (spread=1): {s['R1_n']:>10,}  ({s['regime1_frac']:.1%})")
    print(f"  Regime R2 (spread≥2): {s['R2_n']:>10,}  ({s['regime2_frac']:.1%})")
    print(f'\n  Spread distribution (ticks):')
    for sp, cnt in sorted(s['spread_dist'].items()):
        if sp <= 10:
            pct = cnt / s['total_events']
            bar = '█' * max(1, int(pct * 30))
            print(f'    spread={sp:2d}: {cnt:>8,} ({pct:5.1%}) {bar}')

def extract_depth_snapshots(data: LOBData) -> Tuple[np.ndarray, np.ndarray]:
    ask = (data.events['asksz1'] / SHARE_UNIT).round().clip(1, MAX_SIZE_UNITS).astype(int).values
    bid = (data.events['bidsz1'] / SHARE_UNIT).round().clip(1, MAX_SIZE_UNITS).astype(int).values
    return (ask, bid)

def test_poisson_adequacy(data: LOBData, verbose: bool=True) -> dict:
    from scipy import stats as scipy_stats
    results = {}
    for label, rdata in [('R1', data.regime1), ('R2', data.regime2)]:
        times = rdata['time'].values
        iats = np.diff(times)
        iats = iats[iats > 1e-06]
        if len(iats) < 10:
            continue
        cv = iats.std() / iats.mean()
        acf_lag1 = pd.Series(iats).autocorr(lag=1)
        ks_stat, ks_pval = scipy_stats.kstest(iats, 'expon', args=(0, iats.mean()))
        results[label] = dict(cv=cv, acf_lag1=acf_lag1, ks_stat=ks_stat, ks_pval=ks_pval)
        if verbose:
            print(f"\n  Poisson adequacy — {label}: CV={cv:.3f}  ACF(1)={acf_lag1:.3f}  KS p={ks_pval:.4f} ({('REJECT' if ks_pval < 0.05 else 'FAIL TO REJECT')})")
    return results

def load_all_tickers(tickers: list=None, data_root: Optional[str]=None, verbose: bool=False) -> Dict[str, LOBData]:
    if tickers is None:
        tickers = list(TICKER_TO_DIR.keys())
    result = {}
    for t in tickers:
        print(f"\n{'─' * 60}\nLoading {t}...")
        result[t] = load_lobster(t, data_root=data_root, verbose=verbose)
        s = result[t].summary
        print(f"  {t}: {s['total_events']:,} events  R1={s['regime1_frac']:.1%}  R2={s['regime2_frac']:.1%}  tick=${result[t].tick_size / LOBSTER_PRICE_FACTOR:.4f}")
    return result
if __name__ == '__main__':
    all_data = load_all_tickers(verbose=True)
    print('\nAll tickers loaded successfully.')
    for t, d in all_data.items():
        print(f"  {t}: {d.summary['total_events']:,} events")