import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import warnings
from data_loader import LOBData, SHARE_UNIT
from calibration import CalibratedParams, calibrate_fast, N_SIZES, N_LEVELS
from kbe_engine import ProbabilityTable, run_kbe, N_STATES
warnings.filterwarnings('ignore')
N_BOOT = 1000
N_PERM = 9999
ALPHA = 0.05
BLOCK_MIN = 10
BLOCK_SEC = BLOCK_MIN * 60

@dataclass
class BootstrapResult:
    ticker: str
    quantity: str
    point_est: np.ndarray
    ci_lower: np.ndarray
    ci_upper: np.ndarray
    boot_std: np.ndarray
    n_boot: int
    mean_point: float = 0.0
    mean_ci_lower: float = 0.0
    mean_ci_upper: float = 0.0
    frac_neg_point: float = 0.0
    frac_neg_p_val: float = float('nan')

    def significant_cells(self, alpha: float=ALPHA) -> np.ndarray:
        return (self.ci_lower > 0) | (self.ci_upper < 0)

@dataclass
class DirectionalAccuracyResult:
    ticker: str
    regime: int
    hit_rate: float
    ci_lower: float
    ci_upper: float
    n_predictions: int
    p_value_vs_50: float

def bootstrap_delta_P(lob_data: LOBData, n_boot: int=N_BOOT, block_sec: float=BLOCK_SEC, alpha: float=ALPHA, verbose: bool=True) -> BootstrapResult:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'BLOCK BOOTSTRAP — {lob_data.ticker}')
        print(f'  n_boot={n_boot}  block={block_sec / 60:.0f}min  α={alpha}')
        print(f"{'=' * 60}")
    df = lob_data.events.copy()
    t_start = df['time'].min()
    df['block_id'] = ((df['time'] - t_start) // block_sec).astype(int)
    blocks = df['block_id'].unique()
    n_blocks = len(blocks)
    if verbose:
        print(f'  Total blocks: {n_blocks} (each ~{block_sec / 60:.0f} min)')
    from calibration import calibrate_fast
    params_full = calibrate_fast(lob_data, verbose=False)
    table_full = run_kbe(params_full, verbose=False)
    point_diff = table_full.diff.copy()
    boot_diffs = np.zeros((n_boot, N_STATES, N_STATES))
    rng = np.random.default_rng(42)
    n_failed = 0
    for b in range(n_boot):
        chosen = rng.choice(blocks, size=n_blocks, replace=True)
        boot_df = pd.concat([df[df['block_id'] == bid] for bid in chosen], ignore_index=True)
        boot_df = boot_df.sort_values('time').reset_index(drop=True)
        try:
            boot_lob = _lob_from_df(boot_df, lob_data)
            boot_params = calibrate_fast(boot_lob, verbose=False)
            boot_table = run_kbe(boot_params, verbose=False)
            boot_diffs[b] = boot_table.diff
        except Exception:
            n_failed += 1
            boot_diffs[b] = point_diff
        if verbose and (b + 1) % 200 == 0:
            print(f'  [{b + 1:4d}/{n_boot}] running mean ΔP = {boot_diffs[:b + 1].mean():.4f}')
    if n_failed > 0 and verbose:
        print(f'  WARNING: {n_failed} bootstrap samples failed, used point estimate as fallback')
    lo = alpha / 2 * 100
    hi = (1 - alpha / 2) * 100
    ci_lower = np.percentile(boot_diffs, lo, axis=0)
    ci_upper = np.percentile(boot_diffs, hi, axis=0)
    boot_std = boot_diffs.std(axis=0)
    frac_neg_obs = (point_diff < 0).mean()
    perm_p = permutation_test_fraction(lob_data, frac_neg_obs, n_perm=min(999, N_PERM))
    result = BootstrapResult(ticker=lob_data.ticker, quantity='deltaP', point_est=point_diff, ci_lower=ci_lower, ci_upper=ci_upper, boot_std=boot_std, n_boot=n_boot, mean_point=float(point_diff.mean()), mean_ci_lower=float(ci_lower.mean()), mean_ci_upper=float(ci_upper.mean()), frac_neg_point=float(frac_neg_obs), frac_neg_p_val=float(perm_p))
    if verbose:
        _print_bootstrap_summary(result)
    return result

def _lob_from_df(df: pd.DataFrame, original: LOBData) -> LOBData:
    from data_loader import SHARE_UNIT, MAX_SIZE_UNITS
    r1 = df[df['regime'] == 1].copy().reset_index(drop=True)
    r2 = df[df['regime'] == 2].copy().reset_index(drop=True)
    total = len(df)
    frac_R1 = len(r1) / total if total > 0 else original.mkt_frac_R1
    frac_R2 = len(r2) / total if total > 0 else original.mkt_frac_R2
    n_mkt_R1 = (r1['event_class'] == 'market').sum()
    n_mkt_R2 = (r2['event_class'] == 'market').sum()
    mkt_frac_R1 = n_mkt_R1 / len(r1) if len(r1) > 0 else original.mkt_frac_R1
    mkt_frac_R2 = n_mkt_R2 / len(r2) if len(r2) > 0 else original.mkt_frac_R2
    from data_loader import LOBData
    return LOBData(ticker=original.ticker, events=df, regime1=r1, regime2=r2, total_time=original.total_time, tick_size=original.tick_size, summary={}, mkt_frac_R1=mkt_frac_R1, mkt_frac_R2=mkt_frac_R2)

def _print_bootstrap_summary(r: BootstrapResult) -> None:
    print(f'\n  Bootstrap results — {r.ticker} (n_boot={r.n_boot}):')
    print(f'    mean ΔP       = {r.mean_point:+.4f}  95% CI [{r.mean_ci_lower:+.4f}, {r.mean_ci_upper:+.4f}]')
    print(f'    frac(ΔP<0)    = {r.frac_neg_point:.1%}  perm p-value = {r.frac_neg_p_val:.4f}')
    sig = r.significant_cells().sum()
    print(f'    Sig. cells (CI excl. 0): {sig}/{N_STATES ** 2}')

def permutation_test_fraction(lob_data: LOBData, obs_frac_neg: float, n_perm: int=N_PERM) -> float:
    df = lob_data.events.copy()
    rng = np.random.default_rng(123)
    perm_fracs = np.zeros(n_perm)
    for p in range(n_perm):
        perm_regime = rng.permutation(df['regime'].values)
        df_perm = df.copy()
        df_perm['regime'] = perm_regime
        r1 = df_perm[df_perm['regime'] == 1].copy().reset_index(drop=True)
        r2 = df_perm[df_perm['regime'] == 2].copy().reset_index(drop=True)
        try:
            perm_lob = _lob_from_df(df_perm, lob_data)
            perm_lob.regime1 = r1
            perm_lob.regime2 = r2
            params_perm = calibrate_fast(perm_lob, verbose=False)
            table_perm = run_kbe(params_perm, verbose=False)
            perm_fracs[p] = (table_perm.diff < 0).mean()
        except Exception:
            perm_fracs[p] = 0.5
    obs_dev = abs(obs_frac_neg - 0.5)
    perm_dev = np.abs(perm_fracs - 0.5)
    p_val = float((perm_dev >= obs_dev).mean())
    return p_val

def bootstrap_directional_accuracy(predictions: np.ndarray, outcomes: np.ndarray, n_boot: int=N_BOOT, alpha: float=ALPHA) -> Tuple[float, float, float]:
    n = len(predictions)
    assert len(outcomes) == n
    correct = (predictions == outcomes).astype(float)
    hit_rate = correct.mean()
    rng = np.random.default_rng(7)
    boot_hits = np.zeros(n_boot)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_hits[b] = correct[idx].mean()
    lo = alpha / 2 * 100
    hi = (1 - alpha / 2) * 100
    return (hit_rate, float(np.percentile(boot_hits, lo)), float(np.percentile(boot_hits, hi)))

def binomial_p_value(n_correct: int, n_total: int) -> float:
    try:
        from scipy.stats import binomtest
        return float(binomtest(n_correct, n_total, 0.5, alternative='greater').pvalue)
    except ImportError:
        from scipy.stats import binom_test
        return float(binom_test(n_correct, n_total, 0.5, alternative='greater'))

def cross_ticker_t_test(metric_values: Dict[str, float], null_value: float=0.0) -> dict:
    from scipy.stats import ttest_1samp
    vals = np.array(list(metric_values.values()))
    t_stat, p_val = ttest_1samp(vals, null_value)
    return {'n': len(vals), 'mean': float(vals.mean()), 'std': float(vals.std(ddof=1)), 't_stat': float(t_stat), 'p_value': float(p_val), 'reject_H0': bool(p_val < ALPHA), 'effect_size': float((vals.mean() - null_value) / (vals.std(ddof=1) + 1e-12))}

def bootstrap_hawkes_gap_closure(kbe_emp_mae_boots: np.ndarray, hawkes_emp_mae_boots: np.ndarray, alpha: float=ALPHA) -> Tuple[float, float, float]:
    with np.errstate(divide='ignore', invalid='ignore'):
        closures = np.where(kbe_emp_mae_boots > 1e-08, (kbe_emp_mae_boots - hawkes_emp_mae_boots) / kbe_emp_mae_boots * 100, np.nan)
    valid = closures[np.isfinite(closures)]
    if len(valid) == 0:
        return (float('nan'), float('nan'), float('nan'))
    point = float(valid.mean())
    lo = float(np.percentile(valid, alpha / 2 * 100))
    hi = float(np.percentile(valid, (1 - alpha / 2) * 100))
    return (point, lo, hi)

def run_bootstrap_all(all_lob: Dict[str, LOBData], n_boot: int=N_BOOT, output_dir: Optional[str]=None, verbose: bool=True) -> Dict[str, BootstrapResult]:
    results = {}
    for ticker, lob in all_lob.items():
        print(f"\n{'─' * 60}\nBootstrap: {ticker}")
        res = bootstrap_delta_P(lob, n_boot=n_boot, verbose=verbose)
        results[ticker] = res
        if output_dir:
            import os, pickle
            out = os.path.join(output_dir, ticker)
            os.makedirs(out, exist_ok=True)
            np.savez(os.path.join(out, 'bootstrap_results.npz'), point_est=res.point_est, ci_lower=res.ci_lower, ci_upper=res.ci_upper, boot_std=res.boot_std, mean_point=np.array([res.mean_point]), mean_ci_lower=np.array([res.mean_ci_lower]), mean_ci_upper=np.array([res.mean_ci_upper]), frac_neg_point=np.array([res.frac_neg_point]), frac_neg_p_val=np.array([res.frac_neg_p_val]))
    return results
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_lobster
    print('Running quick bootstrap test on INTC (n_boot=50)...')
    lob = load_lobster('INTC', verbose=False)
    result = bootstrap_delta_P(lob, n_boot=50, verbose=True)
    print(f'\nDone. mean ΔP={result.mean_point:.4f} CI=[{result.mean_ci_lower:.4f},{result.mean_ci_upper:.4f}]')