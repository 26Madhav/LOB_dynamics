import numpy as np
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import os
from calibration import CalibratedParams, RegimeRates, N_SIZES, N_LEVELS
N_STATES = 6
DT = 0.0005
T_HORIZON = 0.2
N_STEPS = int(T_HORIZON / DT)

@dataclass
class ProbabilityTable:
    ticker: str
    R1: np.ndarray
    R2: np.ndarray
    diff: np.ndarray
    z_values: np.ndarray

    def query(self, z1: int, z2: int, regime: int) -> float:
        i = np.clip(z1 - 1, 0, N_STATES - 1)
        j = np.clip(z2 - 1, 0, N_STATES - 1)
        return float(self.R1[i, j] if regime == 1 else self.R2[i, j])

    def save(self, path: str) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ticker=np.array([self.ticker]), R1=self.R1, R2=self.R2, diff=self.diff, z_values=self.z_values)
        print(f'  Saved probability table → {path}')

    @classmethod
    def load(cls, path: str) -> 'ProbabilityTable':
        d = np.load(path, allow_pickle=True)
        ticker = str(d['ticker'][0]) if 'ticker' in d else '?'
        return cls(ticker=ticker, R1=d['R1'], R2=d['R2'], diff=d['diff'], z_values=d['z_values'])

def build_generator(r: RegimeRates, verbose: bool=False) -> np.ndarray:
    n = N_STATES
    total_states = n * n
    L = np.zeros((total_states, total_states))

    def idx(z1: int, z2: int) -> int:
        return (z1 - 1) * n + (z2 - 1)
    rate_sell_sub = r.alpha[:, 0].sum()
    rate_buy_sub = r.beta[:, 0].sum()
    rate_sell_can = r.mu[:, 0].sum()
    rate_buy_can = r.gamma[:, 0].sum()
    rate_mkt_buy = r.mkt_rate * 0.5
    rate_mkt_sell = r.mkt_rate * 0.5

    def mean_size(col: np.ndarray) -> int:
        total = col.sum()
        if total < 1e-10:
            return 1
        return max(1, round(float((np.arange(1, N_SIZES + 1) * col).sum() / total)))
    dz_sell_sub = mean_size(r.alpha[:, 0])
    dz_buy_sub = mean_size(r.beta[:, 0])
    dz_sell_can = mean_size(r.mu[:, 0])
    dz_buy_can = mean_size(r.gamma[:, 0])
    for z1 in range(1, n + 1):
        for z2 in range(1, n + 1):
            s = idx(z1, z2)
            z1n = z1 + dz_sell_sub
            if z1n <= n:
                L[s, idx(z1n, z2)] += rate_sell_sub
            z2n = z2 + dz_buy_sub
            if z2n <= n:
                L[s, idx(z1, z2n)] += rate_buy_sub
            z1n = z1 - dz_sell_can
            if z1n >= 1:
                L[s, idx(z1n, z2)] += rate_sell_can
            z2n = z2 - dz_buy_can
            if z2n >= 1:
                L[s, idx(z1, z2n)] += rate_buy_can
            z1n = z1 - 1
            if z1n >= 1:
                L[s, idx(z1n, z2)] += rate_mkt_buy
            z2n = z2 - 1
            if z2n >= 1:
                L[s, idx(z1, z2n)] += rate_mkt_sell
    for s in range(total_states):
        L[s, s] = -L[s, :].sum()
    if verbose:
        max_diag = np.abs(np.diag(L)).max()
        print(f"    max|L_ii|={max_diag:.4f}  Δt×max|L_ii|={DT * max_diag:.4f}  {('OK' if DT * max_diag < 1 else 'WARN: may be unstable')}")
        print(f'    max|row sum|={np.abs(L.sum(axis=1)).max():.2e} (should be ~0)')
    return L

def solve_kbe(L: np.ndarray, r: RegimeRates, T: float=T_HORIZON, dt: float=DT, verbose: bool=True) -> np.ndarray:
    n = N_STATES
    total_states = n * n
    N = int(T / dt)
    rate_ask_dep = r.mu[:, 0].sum() + r.mkt_rate * 0.5
    rate_bid_dep = r.gamma[:, 0].sum() + r.mkt_rate * 0.5
    w = np.zeros(total_states)
    for z1 in range(1, n + 1):
        for z2 in range(1, n + 1):
            s = (z1 - 1) * n + (z2 - 1)
            eff_ask_dep = rate_ask_dep / z1
            eff_bid_dep = rate_bid_dep / z2
            denom = eff_ask_dep + eff_bid_dep
            w[s] = eff_ask_dep / denom if denom > 0 else 0.5
    I = np.eye(total_states)
    prop = I + dt * L
    for step in range(N):
        w = prop @ w
        w = np.clip(w, 0.0, 1.0)
    return w.reshape(n, n)

def run_kbe(params: CalibratedParams, verbose: bool=True) -> ProbabilityTable:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'KBE SOLVER — {params.ticker}')
        print(f"{'=' * 60}")
    L_R1 = build_generator(params.R1, verbose=verbose)
    if verbose:
        print(f'\n  Solving KBE — R1 (spread=1 tick)...')
    surf_R1 = solve_kbe(L_R1, params.R1, verbose=verbose)
    L_R2 = build_generator(params.R2, verbose=verbose)
    if verbose:
        print(f'\n  Solving KBE — R2 (spread≥2 ticks)...')
    surf_R2 = solve_kbe(L_R2, params.R2, verbose=verbose)
    diff = surf_R2 - surf_R1
    if verbose:
        print(f'\n  ΔP = P_R2 − P_R1:')
        print(f'    mean={diff.mean():+.4f}  max={diff.max():+.4f}  min={diff.min():+.4f}')
        frac_neg = (diff < 0).mean()
        print(f'    {frac_neg:.1%} of states show ΔP < 0')
    table = ProbabilityTable(ticker=params.ticker, R1=surf_R1, R2=surf_R2, diff=diff, z_values=np.arange(1, N_STATES + 1))
    return table

def run_kbe_all(all_params: Dict[str, CalibratedParams], output_dir: Optional[str]=None, verbose: bool=False) -> Dict[str, ProbabilityTable]:
    results = {}
    for ticker, params in all_params.items():
        print(f"\n{'─' * 60}\nKBE: {ticker}")
        table = run_kbe(params, verbose=verbose)
        results[ticker] = table
        if output_dir:
            out = os.path.join(output_dir, ticker, 'prob_lookup.npz')
            os.makedirs(os.path.dirname(out), exist_ok=True)
            table.save(out)
    return results

def kbe_summary_table(all_tables: Dict[str, ProbabilityTable]) -> 'pd.DataFrame':
    import pandas as pd
    rows = []
    for ticker, t in all_tables.items():
        diff = t.diff
        rows.append({'ticker': ticker, 'mean_P_R1': t.R1.mean(), 'mean_P_R2': t.R2.mean(), 'mean_deltaP': diff.mean(), 'frac_neg_dP': (diff < 0).mean(), 'max_deltaP': diff.max(), 'min_deltaP': diff.min(), 'abs_mean_dP': np.abs(diff).mean()})
    return pd.DataFrame(rows)
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_all_tickers
    from calibration import calibrate_all
    all_data = load_all_tickers(verbose=False)
    all_params = calibrate_all(all_data, verbose=False)
    all_tables = run_kbe_all(all_params, verbose=True)
    import pandas as pd
    tbl = kbe_summary_table(all_tables)
    print('\nKBE Summary Table:')
    print(tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}'))