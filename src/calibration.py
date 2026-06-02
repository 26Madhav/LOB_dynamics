import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict
import os
from data_loader import LOBData, MAX_SIZE_UNITS, MAX_PRICE_LEVELS, TOTAL_TIME_SECONDS
SIZES = np.arange(1, MAX_SIZE_UNITS + 1)
LEVELS = np.arange(0, MAX_PRICE_LEVELS)
N_SIZES = len(SIZES)
N_LEVELS = len(LEVELS)

@dataclass
class RegimeRates:
    alpha: np.ndarray
    beta: np.ndarray
    mu: np.ndarray
    gamma: np.ndarray
    T: float
    n_events: int
    regime_label: str
    mkt_rate: float = 0.0

    def total_rate(self) -> float:
        return float(self.alpha.sum() + self.beta.sum() + self.mu.sum() + self.gamma.sum())

@dataclass
class CalibratedParams:
    ticker: str
    R1: RegimeRates
    R2: RegimeRates

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ticker=np.array([self.ticker]), R1_alpha=self.R1.alpha, R1_beta=self.R1.beta, R1_mu=self.R1.mu, R1_gamma=self.R1.gamma, R1_T=self.R1.T, R1_mkt=self.R1.mkt_rate, R2_alpha=self.R2.alpha, R2_beta=self.R2.beta, R2_mu=self.R2.mu, R2_gamma=self.R2.gamma, R2_T=self.R2.T, R2_mkt=self.R2.mkt_rate)
        print(f'  Saved calibrated params → {path}')

    @classmethod
    def load(cls, path: str) -> 'CalibratedParams':
        d = np.load(path, allow_pickle=True)
        ticker = str(d['ticker'][0])
        R1 = RegimeRates(alpha=d['R1_alpha'], beta=d['R1_beta'], mu=d['R1_mu'], gamma=d['R1_gamma'], T=float(d['R1_T']), n_events=0, regime_label='R1', mkt_rate=float(d['R1_mkt']))
        R2 = RegimeRates(alpha=d['R2_alpha'], beta=d['R2_beta'], mu=d['R2_mu'], gamma=d['R2_gamma'], T=float(d['R2_T']), n_events=0, regime_label='R2', mkt_rate=float(d['R2_mkt']))
        return cls(ticker=ticker, R1=R1, R2=R2)

def calibrate_fast(data: LOBData, verbose: bool=True) -> CalibratedParams:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'CALIBRATING — {data.ticker}')
        print(f"{'=' * 60}")
    total_events = len(data.events)
    frac_R1 = len(data.regime1) / total_events
    frac_R2 = len(data.regime2) / total_events
    R1 = _calibrate_regime(data.regime1, 'R1', total_time=data.total_time, frac=frac_R1, mkt_frac=data.mkt_frac_R1, verbose=verbose)
    R2 = _calibrate_regime(data.regime2, 'R2', total_time=data.total_time, frac=frac_R2, mkt_frac=data.mkt_frac_R2, verbose=verbose)
    params = CalibratedParams(ticker=data.ticker, R1=R1, R2=R2)
    if verbose:
        _print_comparison(params)
    return params

def _calibrate_regime(regime_data: pd.DataFrame, label: str, total_time: float, frac: float, mkt_frac: float, verbose: bool=True) -> RegimeRates:
    T = total_time * frac
    alpha = np.zeros((N_SIZES, N_LEVELS))
    beta = np.zeros((N_SIZES, N_LEVELS))
    mu = np.zeros((N_SIZES, N_LEVELS))
    gamma = np.zeros((N_SIZES, N_LEVELS))
    class_to_matrix = {'lambda_minus': alpha, 'lambda_plus': beta, 'C_minus': mu, 'C_plus': gamma}
    for event_class, matrix in class_to_matrix.items():
        subset = regime_data[regime_data['event_class'] == event_class].copy()
        if len(subset) == 0:
            continue
        subset['z_idx'] = (subset['size_units'] - 1).clip(0, N_SIZES - 1).astype(int)
        subset['k_idx'] = subset['rel_level'].clip(0, N_LEVELS - 1).astype(int)
        counts = subset.groupby(['z_idx', 'k_idx']).size().reset_index(name='count')
        for _, row in counts.iterrows():
            z = int(row['z_idx'])
            k = int(row['k_idx'])
            matrix[z, k] = row['count'] / T if T > 0 else 0.0
    n_market = (regime_data['event_class'] == 'market').sum()
    mkt_rate = n_market / T if T > 0 else 0.0
    if verbose:
        total = alpha.sum() + beta.sum() + mu.sum() + gamma.sum()
        print(f'\n  {label}: {len(regime_data):,} events  T={T:.1f}s  total_rate={total:.4f}/s  mkt_rate={mkt_rate:.4f}/s')
    return RegimeRates(alpha=alpha, beta=beta, mu=mu, gamma=gamma, T=T, n_events=len(regime_data), regime_label=label, mkt_rate=mkt_rate)

def _print_comparison(params: CalibratedParams) -> None:
    print(f"\n  {'Matrix':<22} {'R1 total':>10} {'R2 total':>10} {'R2/R1':>7}")
    print(f"  {'─' * 52}")
    for name, r1m, r2m in [('β (buy  submit)', params.R1.beta, params.R2.beta), ('α (sell submit)', params.R1.alpha, params.R2.alpha), ('γ (buy  cancel)', params.R1.gamma, params.R2.gamma), ('μ (sell cancel)', params.R1.mu, params.R2.mu)]:
        r1 = r1m.sum()
        r2 = r2m.sum()
        ratio = r2 / r1 if r1 > 0 else float('nan')
        print(f'  {name:<22} {r1:>10.4f} {r2:>10.4f} {ratio:>7.3f}x')

def calibrate_all(all_data: Dict[str, LOBData], output_dir: Optional[str]=None, verbose: bool=True) -> Dict[str, CalibratedParams]:
    results = {}
    for ticker, lob in all_data.items():
        params = calibrate_fast(lob, verbose=verbose)
        results[ticker] = params
        if output_dir:
            out = os.path.join(output_dir, ticker, 'calibrated_params.npz')
            os.makedirs(os.path.dirname(out), exist_ok=True)
            params.save(out)
    return results

def rate_summary_table(all_params: Dict[str, CalibratedParams]) -> pd.DataFrame:
    rows = []
    for ticker, p in all_params.items():
        for regime, r in [('R1', p.R1), ('R2', p.R2)]:
            total = r.total_rate()
            rows.append({'ticker': ticker, 'regime': regime, 'beta_total': r.beta.sum(), 'alpha_total': r.alpha.sum(), 'gamma_total': r.gamma.sum(), 'mu_total': r.mu.sum(), 'mkt_rate': r.mkt_rate, 'total_rate': total, 'T_seconds': r.T, 'buy_sell_imbalance': (r.beta.sum() - r.alpha.sum()) / (r.beta.sum() + r.alpha.sum() + 1e-12)})
    return pd.DataFrame(rows)
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_all_tickers
    all_data = load_all_tickers(verbose=False)
    all_params = calibrate_all(all_data, verbose=True)
    tbl = rate_summary_table(all_params)
    print('\n\nRate Summary Table:')
    print(tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}'))