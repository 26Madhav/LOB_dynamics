import numpy as np
import pandas as pd
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')
from data_loader import LOBData, SHARE_UNIT
from calibration import CalibratedParams
from kbe_engine import ProbabilityTable, N_STATES
from bootstrap import bootstrap_directional_accuracy, binomial_p_value
TICK_USD = 0.01

@dataclass
class EconomicResult:
    ticker: str
    dir_acc_R1: float
    dir_acc_R2: float
    dir_acc_ci_R1: Tuple[float, float]
    dir_acc_ci_R2: Tuple[float, float]
    dir_acc_pval_R1: float
    dir_acc_pval_R2: float
    n_pred_R1: int
    n_pred_R2: int
    log_score_R1_model: float
    log_score_R2_model: float
    log_score_R1_baseline: float
    log_score_R2_baseline: float
    log_score_improvement_R1: float
    log_score_improvement_R2: float
    adv_sel_cost_R1: float
    adv_sel_cost_R2: float
    adv_sel_reduction: float
    depth_weighted_acc_R1: float
    depth_weighted_acc_R2: float

def compute_directional_accuracy(kbe_table: ProbabilityTable, lob_data: LOBData, n_boot: int=500, verbose: bool=True) -> dict:
    if verbose:
        print(f"\n  {'─' * 50}")
        print(f'  DIRECTIONAL ACCURACY — {lob_data.ticker}')
        print(f"  {'─' * 50}")
    df = lob_data.events.copy()
    ask_px = df['ask1'].values
    n = len(ask_px)
    next_up = np.full(n, np.nan)
    ask_diff = np.diff(ask_px)
    change_idx = np.where(ask_diff != 0)[0]
    for ci in change_idx:
        direction = 1 if ask_diff[ci] > 0 else 0
        next_up[ci] = direction
    last_change = -1
    for ci in change_idx:
        for i in range(last_change + 1, ci + 1):
            next_up[i] = 1 if ask_diff[ci] > 0 else 0
        last_change = ci
    df['next_up'] = next_up
    df['ask_depth'] = (df['asksz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    df['bid_depth'] = (df['bidsz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    results = {}
    for regime in [1, 2]:
        sub = df[(df['regime'] == regime) & df['next_up'].notna()].copy()
        if len(sub) < 50:
            results[f'R{regime}'] = None
            continue
        probs = np.array([kbe_table.query(z1, z2, regime) for z1, z2 in zip(sub['ask_depth'].values, sub['bid_depth'].values)])
        non_tie = np.abs(probs - 0.5) > 0.01
        preds = (probs[non_tie] > 0.5).astype(int)
        actuals = sub['next_up'].values[non_tie].astype(int)
        hit_rate, ci_lo, ci_hi = bootstrap_directional_accuracy(preds, actuals, n_boot=n_boot)
        n_correct = int((preds == actuals).sum())
        p_val = binomial_p_value(n_correct, len(preds))
        weights = np.abs(probs[non_tie] - 0.5)
        depth_weighted = float(np.average((preds == actuals).astype(float), weights=weights))
        results[f'R{regime}'] = {'hit_rate': float(hit_rate), 'ci_lower': float(ci_lo), 'ci_upper': float(ci_hi), 'p_value_vs_50': float(p_val), 'n_predictions': int(len(preds)), 'depth_weighted': float(depth_weighted), 'mean_prob': float(probs.mean())}
        if verbose:
            sig = '✓ SIGNIFICANT' if p_val < 0.05 else '✗ not significant'
            print(f'\n  R{regime}: hit_rate={hit_rate:.3f} 95%CI=[{ci_lo:.3f},{ci_hi:.3f}]  p={p_val:.4f} {sig}')
            print(f'    n_predictions={len(preds):,}  depth_weighted_acc={depth_weighted:.3f}')
    return results

def compute_log_score(kbe_table: ProbabilityTable, lob_data: LOBData, verbose: bool=True) -> dict:
    if verbose:
        print(f'\n  LOG-SCORE — {lob_data.ticker}')
    df = lob_data.events.copy()
    ask_px = df['ask1'].values
    ask_diff = np.diff(ask_px)
    next_up = np.full(len(df), np.nan)
    last_change = -1
    change_idx = np.where(ask_diff != 0)[0]
    for ci in change_idx:
        direction = 1 if ask_diff[ci] > 0 else 0
        for i in range(last_change + 1, ci + 1):
            next_up[i] = direction
        last_change = ci
    df['next_up'] = next_up
    df['ask_depth'] = (df['asksz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    df['bid_depth'] = (df['bidsz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    results = {}
    baseline_log_score = np.log(0.5)
    for regime in [1, 2]:
        sub = df[(df['regime'] == regime) & df['next_up'].notna()].copy()
        if len(sub) < 50:
            continue
        probs = np.array([kbe_table.query(z1, z2, regime) for z1, z2 in zip(sub['ask_depth'].values, sub['bid_depth'].values)])
        probs = np.clip(probs, 1e-06, 1 - 1e-06)
        actuals = sub['next_up'].values.astype(int)
        log_scores = np.where(actuals == 1, np.log(probs), np.log(1 - probs))
        model_ls = float(log_scores.mean())
        improvement = model_ls - baseline_log_score
        results[f'R{regime}'] = {'model_log_score': model_ls, 'baseline_log_score': baseline_log_score, 'improvement': improvement, 'n_obs': len(sub)}
        if verbose:
            print(f'  R{regime}: log-score={model_ls:.4f}  baseline={baseline_log_score:.4f}  improvement={improvement:+.4f}')
    return results

def compute_adverse_selection(kbe_table: ProbabilityTable, lob_data: LOBData, verbose: bool=True) -> dict:
    if verbose:
        print(f'\n  ADVERSE SELECTION — {lob_data.ticker}')
    df = lob_data.events.copy()
    df['ask_depth'] = (df['asksz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    df['bid_depth'] = (df['bidsz1'] / SHARE_UNIT).round().clip(1, N_STATES).astype(int)
    results = {}
    for regime in [1, 2]:
        sub = df[df['regime'] == regime]
        if len(sub) < 50:
            continue
        probs = np.array([kbe_table.query(z1, z2, regime) for z1, z2 in zip(sub['ask_depth'].values, sub['bid_depth'].values)])
        adv_sel_ticks = probs
        mean_adv_sel = float(adv_sel_ticks.mean())
        n = N_STATES
        adv_by_state = np.full((n, n), np.nan)
        for z1 in range(1, n + 1):
            for z2 in range(1, n + 1):
                mask = (sub['ask_depth'].values == z1) & (sub['bid_depth'].values == z2)
                if mask.sum() >= 5:
                    adv_by_state[z1 - 1, z2 - 1] = probs[mask].mean()
        results[f'R{regime}'] = {'mean_adv_sel_ticks': mean_adv_sel, 'mean_adv_sel_usd': mean_adv_sel * TICK_USD, 'by_state': adv_by_state, 'n_obs': len(sub)}
        if verbose:
            print(f'  R{regime}: E[adv_sel]={mean_adv_sel:.4f} ticks = ${mean_adv_sel * TICK_USD:.4f}')
    if 'R1' in results and 'R2' in results:
        reduction = results['R2']['mean_adv_sel_ticks'] - results['R1']['mean_adv_sel_ticks']
        results['regime_difference'] = float(reduction)
        if verbose:
            direction = 'HIGHER' if reduction > 0 else 'LOWER'
            print(f'  R2 vs R1: Δadv_sel = {reduction:+.4f} ticks ({direction} in wide-spread regime)')
    return results

def run_economic_analysis(kbe_table: ProbabilityTable, lob_data: LOBData, n_boot: int=500, verbose: bool=True) -> dict:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'ECONOMIC ANALYSIS — {lob_data.ticker}')
        print(f"{'=' * 60}")
    dir_acc = compute_directional_accuracy(kbe_table, lob_data, n_boot=n_boot, verbose=verbose)
    log_sc = compute_log_score(kbe_table, lob_data, verbose=verbose)
    adv_sel = compute_adverse_selection(kbe_table, lob_data, verbose=verbose)
    return {'ticker': lob_data.ticker, 'directional_acc': dir_acc, 'log_score': log_sc, 'adverse_selection': adv_sel}

def run_economic_all(all_tables: Dict[str, ProbabilityTable], all_lob: Dict[str, LOBData], output_dir: Optional[str]=None, n_boot: int=500, verbose: bool=True) -> Dict[str, dict]:
    results = {}
    for ticker in all_tables:
        print(f"\n{'─' * 60}\nEconomic Analysis: {ticker}")
        results[ticker] = run_economic_analysis(all_tables[ticker], all_lob[ticker], n_boot=n_boot, verbose=verbose)
    return results

def economic_summary_table(all_results: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for ticker, res in all_results.items():
        row = {'ticker': ticker}
        for regime in [1, 2]:
            rk = f'R{regime}'
            da = res.get('directional_acc', {}).get(rk)
            if da:
                row[f'dir_acc_{rk}'] = da['hit_rate']
                row[f'dir_acc_{rk}_ci_lo'] = da['ci_lower']
                row[f'dir_acc_{rk}_ci_hi'] = da['ci_upper']
                row[f'dir_acc_{rk}_pval'] = da['p_value_vs_50']
            ls = res.get('log_score', {}).get(rk)
            if ls:
                row[f'log_score_impr_{rk}'] = ls['improvement']
            adv = res.get('adverse_selection', {}).get(rk)
            if adv:
                row[f'adv_sel_{rk}'] = adv['mean_adv_sel_ticks']
        row['adv_sel_diff'] = res.get('adverse_selection', {}).get('regime_difference', np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_lobster
    from calibration import calibrate_fast
    from kbe_engine import run_kbe
    print('Quick economic test on INTC...')
    lob = load_lobster('INTC', verbose=False)
    params = calibrate_fast(lob, verbose=False)
    table = run_kbe(params, verbose=False)
    result = run_economic_analysis(table, lob, n_boot=100, verbose=True)
    print('\nDone.')