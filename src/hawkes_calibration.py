import numpy as np
import pandas as pd
from pathlib import Path
from scipy.optimize import minimize
import warnings
import os
import time
from typing import Dict, Optional
warnings.filterwarnings('ignore')
N_TYPES = 4
N_DEPTHS = 10
XI_BINS = 6
N_RESTARTS = 5
MU_FLOOR = 0.001
N_MAX = 0.95
STREAM_NAMES = ['sell_submit', 'buy_submit', 'sell_cancel', 'buy_cancel']

def _negloglik(params, times, T):
    mu, n, beta = params
    if mu <= 0 or n <= 0 or n >= 1 or (beta <= 0):
        return 1000000000000000.0
    alpha = n * beta
    k = len(times)
    if k == 0:
        return mu * T
    R = np.zeros(k)
    if k > 1:
        dt = np.diff(times)
        decay = np.exp(-np.minimum(beta * dt, 500.0))
        for i in range(1, k):
            R[i] = decay[i - 1] * (1.0 + R[i - 1])
    tail = T - times
    compensator = alpha * np.sum(1.0 - np.exp(-np.minimum(beta * tail, 500.0)))
    lam = mu + alpha * R
    lam = np.maximum(lam, 1e-12)
    return mu * T + compensator - np.sum(np.log(lam))

def fit_hawkes_stream(times: np.ndarray, T: float, rng) -> dict:
    n_ev = len(times)
    rate_guess = max(n_ev / T, MU_FLOOR) if T > 0 else MU_FLOOR
    fallback = dict(mu=rate_guess, alpha=0.0, beta=1.0, branching_ratio=0.0, log_lik=-rate_guess * T + n_ev * np.log(rate_guess + 1e-12), converged=False, fallback=True, n_events=n_ev)
    if n_ev < 15:
        return fallback
    best_nll, best_x, best_ok = (np.inf, None, False)
    bounds = [(MU_FLOOR, None), (1e-06, N_MAX), (0.01, 500.0)]
    for _ in range(N_RESTARTS):
        x0 = [rng.uniform(0.3, 2.0) * rate_guess, rng.uniform(0.05, 0.6), np.log(2) / rng.uniform(0.1, 30.0)]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                res = minimize(_negloglik, x0, args=(times, T), method='L-BFGS-B', bounds=bounds, options=dict(maxiter=2000, ftol=1e-13, gtol=1e-09))
            if np.isfinite(res.fun) and res.fun < best_nll:
                best_nll, best_x, best_ok = (res.fun, res.x.copy(), res.success)
        except Exception:
            pass
    if best_x is None:
        return fallback
    mu_h, n_h, beta_h = best_x
    mu_h = max(float(mu_h), MU_FLOOR)
    return dict(mu=mu_h, alpha=float(n_h * beta_h), beta=float(beta_h), branching_ratio=float(n_h), log_lik=float(-best_nll), converged=bool(best_ok), fallback=False, n_events=n_ev)

def calibrate_hawkes_regime(streams: Dict[str, np.ndarray], regime: int, rng, verbose: bool=True) -> tuple:
    mu_arr = np.full((N_TYPES, N_DEPTHS, XI_BINS), MU_FLOOR)
    alpha_arr = np.zeros((N_TYPES, N_DEPTHS, XI_BINS))
    beta_arr = np.ones((N_TYPES, N_DEPTHS, XI_BINS))
    diag = []
    t0 = time.time()
    total = N_TYPES * N_DEPTHS
    done = 0
    for ti in range(N_TYPES):
        for di in range(1, N_DEPTHS + 1):
            prefix = f'R{regime}_type{ti}_z{di}'
            all_times = streams.get(f'{prefix}_times', np.array([]))
            T_arr = streams.get(f'{prefix}_T', np.array([23400.0]))
            T_val = float(T_arr[0]) if len(T_arr) > 0 else 23400.0
            xi_arr = streams.get(f'{prefix}_xi', np.array([], dtype=int))
            if len(all_times) == 0:
                done += 1
                for xi in range(XI_BINS):
                    diag.append(_diag_row(regime, ti, di - 1, xi, MU_FLOOR, 0.0, 1.0, 0.0, 0, np.nan, False, True))
                continue
            order = np.argsort(all_times)
            all_times = all_times[order]
            if len(xi_arr) == len(all_times):
                xi_arr = xi_arr[order]
            else:
                from hawkes_data_loader import compute_excitement_bins
                xi_arr = compute_excitement_bins(all_times)
            for xi_bin in range(XI_BINS):
                if len(xi_arr) == len(all_times):
                    mask = xi_arr == xi_bin
                    times_xi = all_times[mask]
                else:
                    times_xi = all_times
                res = fit_hawkes_stream(times_xi, T_val, rng)
                mu_arr[ti, di - 1, xi_bin] = res['mu']
                alpha_arr[ti, di - 1, xi_bin] = res['alpha']
                beta_arr[ti, di - 1, xi_bin] = res['beta']
                diag.append(_diag_row(regime, ti, di - 1, xi_bin, res['mu'], res['alpha'], res['beta'], res['branching_ratio'], res['n_events'], res['log_lik'], res['converged'], res['fallback']))
            done += 1
            if verbose and done % 10 == 0:
                elapsed = time.time() - t0
                eta = elapsed / done * (total - done)
                print(f'    R{regime}: {100 * done / total:.0f}%  [{STREAM_NAMES[ti]} d={di}]  {elapsed:.0f}s elapsed  ETA {eta:.0f}s')
    return (mu_arr, alpha_arr, beta_arr, diag)

def _diag_row(regime, ti, di, xi, mu, alpha, beta, br, n_ev, ll, conv, fb):
    return dict(regime=f'R{regime}', type_idx=ti, type_label=STREAM_NAMES[ti], depth=di + 1, xi_bin=xi, mu=mu, alpha=alpha, beta=beta, branching_ratio=br, n_events=n_ev, log_lik=ll, converged=conv, fallback=fb)

def calibrate_hawkes(streams: Dict[str, np.ndarray], ticker: str, output_dir: Optional[str]=None, seed: int=42, verbose: bool=True) -> dict:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'HAWKES CALIBRATION — {ticker}')
        print(f"{'=' * 60}")
    rng = np.random.default_rng(seed)
    all_params = {}
    all_diag = []
    for regime in [1, 2]:
        if verbose:
            print(f'\n  Regime R{regime}...')
        mu, alpha, beta, diag = calibrate_hawkes_regime(streams, regime, rng, verbose=verbose)
        all_params[f'R{regime}_mu'] = mu
        all_params[f'R{regime}_alpha'] = alpha
        all_params[f'R{regime}_beta'] = beta
        all_diag.extend(diag)
        if verbose:
            br_vals = np.array([d['branching_ratio'] for d in diag if not d['fallback']])
            if len(br_vals) > 0:
                print(f'  R{regime} branching ratios: mean={br_vals.mean():.4f}  max={br_vals.max():.4f}  n_subcritical={(br_vals < 1).mean():.1%}')
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        params_path = os.path.join(output_dir, f'{ticker}_hawkes_params.npz')
        np.savez(params_path, **all_params)
        diag_path = os.path.join(output_dir, f'{ticker}_hawkes_diagnostics.csv')
        pd.DataFrame(all_diag).to_csv(diag_path, index=False)
        if verbose:
            print(f'\n  Saved params → {params_path}')
            print(f'  Saved diagnostics → {diag_path}')
    return all_params

def print_hawkes_summary(all_params: dict) -> None:
    for regime in [1, 2]:
        rk = f'R{regime}'
        mu = all_params[f'{rk}_mu']
        alpha = all_params[f'{rk}_alpha']
        beta = all_params[f'{rk}_beta']
        with np.errstate(divide='ignore', invalid='ignore'):
            eta = np.where(beta > 0, alpha / beta, 0.0)
        print(f'\n  {rk} — branching ratios η = α/β:')
        for ti, name in enumerate(STREAM_NAMES):
            print(f'    {name:15s}: mean_η={eta[ti].mean():.4f}  max_η={eta[ti].max():.4f}  subcritical={(eta[ti] < 1).mean():.1%}')
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_lobster
    from hawkes_data_loader import extract_hawkes_streams
    lob = load_lobster('INTC', verbose=False)
    streams = extract_hawkes_streams(lob, verbose=False)
    params = calibrate_hawkes(streams, 'INTC', verbose=True)
    print_hawkes_summary(params)