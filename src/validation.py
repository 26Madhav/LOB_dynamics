import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Optional, Dict, Tuple
import warnings
from data_loader import LOBData, SHARE_UNIT
from calibration import CalibratedParams, RegimeRates, N_SIZES
from kbe_engine import ProbabilityTable, N_STATES
try:
    from joblib import Parallel, delayed
    HAS_JOBLIB = True
except ImportError:
    HAS_JOBLIB = False
warnings.filterwarnings('ignore')
N_MC = 1000
MC_MAX_STEPS = 20000
MC_MAX_TIME = 5.0

def _build_rate_structure(r: RegimeRates) -> dict:
    events = []
    for z_idx in range(N_SIZES):
        z = z_idx + 1
        rate = float(r.mu[z_idx, 0])
        if rate > 1e-08:
            events.append({'type': 'sell_can', 'rate': rate, 'dz1': -z, 'dz2': 0})
    for z_idx in range(N_SIZES):
        z = z_idx + 1
        rate = float(r.gamma[z_idx, 0])
        if rate > 1e-08:
            events.append({'type': 'buy_can', 'rate': rate, 'dz1': 0, 'dz2': -z})
    rate_mkt = r.mkt_rate * 0.5
    if rate_mkt > 1e-08:
        events.append({'type': 'mkt_buy', 'rate': rate_mkt, 'dz1': -1, 'dz2': 0})
        events.append({'type': 'mkt_sell', 'rate': rate_mkt, 'dz1': 0, 'dz2': -1})
    for z_idx in range(N_SIZES):
        z = z_idx + 1
        rate = float(r.alpha[z_idx, 0])
        if rate > 1e-08:
            events.append({'type': 'sell_sub', 'rate': rate, 'dz1': +z, 'dz2': 0})
    for z_idx in range(N_SIZES):
        z = z_idx + 1
        rate = float(r.beta[z_idx, 0])
        if rate > 1e-08:
            events.append({'type': 'buy_sub', 'rate': rate, 'dz1': 0, 'dz2': +z})
    rates = np.array([e['rate'] for e in events])
    dz1 = np.array([e['dz1'] for e in events])
    dz2 = np.array([e['dz2'] for e in events])
    return {'rates': rates, 'dz1': dz1, 'dz2': dz2, 'n': len(events)}

def _simulate_one_state(z1_init: int, z2_init: int, rate_struct: dict, n_mc: int, seed: int) -> Tuple[float, float, int]:
    rates = rate_struct['rates']
    dz1 = rate_struct['dz1']
    dz2 = rate_struct['dz2']
    n_ev = rate_struct['n']
    rng = np.random.default_rng(seed)
    outcomes = np.empty(n_mc, dtype=np.float64)
    for run in range(n_mc):
        z1, z2, t, price_move = (z1_init, z2_init, 0.0, None)
        for _ in range(MC_MAX_STEPS):
            total_rate = rates.sum()
            if total_rate < 1e-10:
                price_move = 0.5
                break
            t += rng.exponential(1.0 / total_rate)
            if t > MC_MAX_TIME:
                ask_dep_rates = rates[dz1 < 0].sum()
                bid_dep_rates = rates[dz2 < 0].sum()
                eff_ask = ask_dep_rates / z1
                eff_bid = bid_dep_rates / z2
                denom = eff_ask + eff_bid
                price_move = eff_ask / denom if denom > 0 else 0.5
                break
            ev_idx = rng.choice(n_ev, p=rates / total_rate)
            z1n = z1 + int(dz1[ev_idx])
            z2n = z2 + int(dz2[ev_idx])
            if z1n <= 0:
                price_move = 1
                break
            if z2n <= 0:
                price_move = 0
                break
            z1 = min(z1n, N_STATES)
            z2 = min(z2n, N_STATES)
        outcomes[run] = price_move if price_move is not None else 0.5
    mean = float(outcomes.mean())
    std_err = float(outcomes.std() / np.sqrt(n_mc))
    return (mean, std_err, n_mc)

def run_monte_carlo(params: CalibratedParams, n_mc: int=N_MC, n_jobs: int=-1, verbose: bool=True) -> Dict[str, np.ndarray]:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'MONTE CARLO — {params.ticker}  (n_mc={n_mc})')
        print(f"{'=' * 60}")
    results = {}
    for regime, r in [(1, params.R1), (2, params.R2)]:
        rk = f'R{regime}'
        rate_struct = _build_rate_structure(r)
        n = N_STATES
        mc_surf = np.zeros((n, n))
        std_surf = np.zeros((n, n))
        n_surf = np.zeros((n, n), dtype=int)
        state_pairs = [(z1, z2) for z1 in range(1, n + 1) for z2 in range(1, n + 1)]
        if HAS_JOBLIB and n_jobs != 1:
            job_results = Parallel(n_jobs=n_jobs, verbose=0)((delayed(_simulate_one_state)(z1, z2, rate_struct, n_mc, z1 * 100 + z2) for z1, z2 in state_pairs))
        else:
            job_results = [_simulate_one_state(z1, z2, rate_struct, n_mc, z1 * 100 + z2) for z1, z2 in state_pairs]
        for (z1, z2), (mean, std_err, n_obs) in zip(state_pairs, job_results):
            i, j = (z1 - 1, z2 - 1)
            mc_surf[i, j] = mean
            std_surf[i, j] = std_err
            n_surf[i, j] = n_obs
        results[f'mc_{rk}'] = mc_surf
        results[f'std_{rk}'] = std_surf
        results[f'n_{rk}'] = n_surf
        if verbose:
            print(f'  {rk}: mean MC = {mc_surf.mean():.4f}  range=[{mc_surf.min():.4f},{mc_surf.max():.4f}]')
    return results

def compute_empirical_surface(data: LOBData, verbose: bool=True) -> Dict[str, np.ndarray]:
    if verbose:
        print(f'\n  EMPIRICAL SURFACE — {data.ticker}')
    df = data.events.copy()
    ask_px = df['ask1'].values
    n = len(ask_px)
    ask_diff = np.diff(ask_px)
    next_up = np.full(n, np.nan)
    change_idx = np.where(ask_diff != 0)[0]
    last = -1
    for ci in change_idx:
        direction = 1 if ask_diff[ci] > 0 else 0
        for i in range(last + 1, ci + 1):
            next_up[i] = direction
        last = ci
    df['next_up'] = next_up
    df['ask_depth'] = (df['asksz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    df['bid_depth'] = (df['bidsz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    emp = {}
    n_states = N_STATES
    MIN_OBS = 10
    for regime in [1, 2]:
        rk = f'R{regime}'
        sub = df[(df['regime'] == regime) & df['next_up'].notna()].copy()
        surf = np.full((n_states, n_states), np.nan)
        n_obs = np.zeros((n_states, n_states), dtype=int)
        grp = sub.groupby(['ask_depth', 'bid_depth'])['next_up'].agg(['mean', 'count']).reset_index()
        for _, row in grp.iterrows():
            z1 = int(row['ask_depth']) - 1
            z2 = int(row['bid_depth']) - 1
            if 0 <= z1 < n_states and 0 <= z2 < n_states:
                if row['count'] >= MIN_OBS:
                    surf[z1, z2] = row['mean']
                    n_obs[z1, z2] = int(row['count'])
        n_populated = int(np.isfinite(surf).sum())
        emp[f'emp_{rk}'] = surf
        emp[f'emp_n_{rk}'] = n_obs
        if verbose:
            total_obs = sub['next_up'].notna().sum()
            overall_up = sub['next_up'].mean()
            print(f'  {rk}: {total_obs:,} labeled events  P(up)={overall_up:.4f}  {n_populated}/{n_states ** 2} cells populated (≥{MIN_OBS} obs)')
    return emp

def three_way_comparison(kbe_table: ProbabilityTable, mc_results: dict, emp_results: dict, verbose: bool=True) -> pd.DataFrame:
    rows = []
    n = N_STATES
    for regime in [1, 2]:
        rk = f'R{regime}'
        kbe = kbe_table.R1 if regime == 1 else kbe_table.R2
        mc = mc_results.get(f'mc_{rk}', np.full((n, n), np.nan))
        emp = emp_results.get(f'emp_{rk}', np.full((n, n), np.nan))
        n_e = emp_results.get(f'emp_n_{rk}', np.zeros((n, n), dtype=int))
        std = mc_results.get(f'std_{rk}', np.full((n, n), np.nan))
        for i in range(n):
            for j in range(n):
                row = {'ticker': kbe_table.ticker, 'regime': regime, 'z1': i + 1, 'z2': j + 1, 'KBE': float(kbe[i, j]), 'MC': float(mc[i, j]), 'MC_std': float(std[i, j]), 'Empirical': float(emp[i, j]) if np.isfinite(emp[i, j]) else np.nan, 'Emp_n': int(n_e[i, j]), 'KBE_MC_err': float(abs(kbe[i, j] - mc[i, j])), 'KBE_Emp_err': float(abs(kbe[i, j] - emp[i, j])) if np.isfinite(emp[i, j]) else np.nan, 'MC_Emp_err': float(abs(mc[i, j] - emp[i, j])) if np.isfinite(emp[i, j]) else np.nan}
                rows.append(row)
    df = pd.DataFrame(rows)
    if verbose:
        for regime in [1, 2]:
            sub = df[df['regime'] == regime]
            mae_km = sub['KBE_MC_err'].mean()
            mae_ke = sub['KBE_Emp_err'].dropna().mean()
            mae_me = sub['MC_Emp_err'].dropna().mean()
            print(f'\n  R{regime}: KBE-MC MAE={mae_km:.4f}  KBE-Emp MAE={mae_ke:.4f}  MC-Emp MAE={mae_me:.4f}')
    return df

def run_validation_all(all_params: Dict[str, CalibratedParams], all_tables: Dict[str, ProbabilityTable], all_lob: Dict[str, LOBData], n_mc: int=N_MC, output_dir: Optional[str]=None, verbose: bool=False) -> Dict[str, pd.DataFrame]:
    import os
    results = {}
    for ticker in all_params:
        print(f"\n{'─' * 60}\nValidation: {ticker}")
        params = all_params[ticker]
        table = all_tables[ticker]
        lob = all_lob[ticker]
        mc_res = run_monte_carlo(params, n_mc=n_mc, verbose=verbose)
        emp_res = compute_empirical_surface(lob, verbose=verbose)
        cmp_df = three_way_comparison(table, mc_res, emp_res, verbose=True)
        results[ticker] = cmp_df
        if output_dir:
            out = os.path.join(output_dir, ticker)
            os.makedirs(out, exist_ok=True)
            cmp_df.to_csv(os.path.join(out, 'validation_table.csv'), index=False)
            np.savez(os.path.join(out, 'validation_arrays.npz'), **mc_res, **emp_res)
    return results
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_lobster
    from calibration import calibrate_fast
    from kbe_engine import run_kbe
    print('Validation test on INTC (n_mc=200)...')
    lob = load_lobster('INTC', verbose=False)
    params = calibrate_fast(lob, verbose=False)
    table = run_kbe(params, verbose=False)
    mc_res = run_monte_carlo(params, n_mc=200, verbose=True)
    emp_res = compute_empirical_surface(lob, verbose=True)
    cmp = three_way_comparison(table, mc_res, emp_res, verbose=True)
    print(f'\nValidation table: {len(cmp)} rows')
    print(cmp.groupby('regime')[['KBE_MC_err', 'KBE_Emp_err']].mean())