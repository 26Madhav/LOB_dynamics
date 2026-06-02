import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional, Tuple
import time
import warnings
warnings.filterwarnings('ignore')
from data_loader import LOBData, SHARE_UNIT
from kbe_engine import ProbabilityTable, N_STATES
N_TYPES = 4
XI_BINS = 6
D_GRID = N_STATES
Z = 10

def depth_idx(e_type: int, z1: int, z2: int, max_d: int) -> int:
    raw = z1 - 1 if e_type in (0, 2) else z2 - 1
    return min(raw, max_d - 1)

def hawkes_intensity(mu, alpha, beta, e_type, z1, z2, xi, A_e, elapsed):
    xi_idx = min(xi, XI_BINS - 1)
    d_idx = depth_idx(e_type, z1, z2, mu.shape[1])
    mu_e = float(mu[e_type, d_idx, :].mean())
    alpha_e = float(alpha[e_type, d_idx, xi_idx])
    beta_e = float(beta[e_type, d_idx, xi_idx])
    lam = mu_e + alpha_e * np.exp(-beta_e * max(elapsed, 0)) * A_e
    return (max(lam, 1e-12), beta_e)

def stationary_A(mu, alpha, beta, z1, z2) -> np.ndarray:
    A0 = np.zeros(N_TYPES)
    for e in range(N_TYPES):
        d = depth_idx(e, z1, z2, mu.shape[1])
        vals = []
        for xi in range(XI_BINS):
            mu_e = float(mu[e, d, xi])
            alpha_e = float(alpha[e, d, xi])
            beta_e = float(beta[e, d, xi])
            denom = beta_e - alpha_e
            if denom > 1e-06 and mu_e > 0:
                vals.append(mu_e / denom)
        A0[e] = float(np.mean(vals)) if vals else 0.0
    return A0

class HawkesLOBSimulator:

    def __init__(self, mu, alpha, beta, T_burnin: float=2.0, seed: int=42):
        self.mu = mu
        self.alpha = alpha
        self.beta = beta
        self.T_burnin = T_burnin
        self.rng = np.random.default_rng(seed)

    def _one_step(self, z1, z2, xi, A, t_last, t_now):
        rates = np.empty(N_TYPES)
        betas = np.empty(N_TYPES)
        for e in range(N_TYPES):
            r, b = hawkes_intensity(self.mu, self.alpha, self.beta, e, z1, z2, xi, A[e], t_now - t_last[e])
            rates[e] = r
            betas[e] = b
        total = rates.sum()
        if total < 1e-12:
            return None
        dt = self.rng.exponential(1.0 / total)
        t_next = t_now + dt
        e_type = int(self.rng.choice(N_TYPES, p=rates / total))
        new_A = A.copy()
        new_t_last = t_last.copy()
        for e in range(N_TYPES):
            new_A[e] = np.exp(-betas[e] * (t_next - t_last[e])) * A[e]
        new_A[e_type] += 1.0
        new_t_last[e_type] = t_next
        new_xi = min(int(new_A.sum()), XI_BINS - 1)
        return (t_next, e_type, new_A, new_t_last, new_xi)

    def _burnin(self, z1, z2):
        A = stationary_A(self.mu, self.alpha, self.beta, z1, z2)
        xi = min(int(A.sum()), XI_BINS - 1)
        t_last = np.zeros(N_TYPES)
        t_now = 0.0
        while t_now < self.T_burnin:
            result = self._one_step(z1, z2, xi, A, t_last, t_now)
            if result is None:
                break
            t_now, e_type, A, t_last, xi = result
            if e_type == 0:
                z1 = min(z1 + 1, Z)
            elif e_type == 1:
                z2 = min(z2 + 1, Z)
            elif e_type == 2:
                z1 = max(z1 - 1, 1)
            elif e_type == 3:
                z2 = max(z2 - 1, 1)
        t_last -= t_now
        return (z1, z2, xi, A, t_last)

    def simulate_batch(self, z1_0, z2_0, T, n_paths) -> Tuple[float, float]:
        ask_up_first = 0
        moved_count = 0
        for _ in range(n_paths):
            z1, z2, xi, A, t_last = self._burnin(z1_0, z2_0)
            z1_init = z1
            t_now = 0.0
            path_moved = False
            path_up_first = False
            while t_now < T:
                result = self._one_step(z1, z2, xi, A, t_last, t_now)
                if result is None:
                    break
                t_next, e_type, A, t_last, xi = result
                if t_next > T:
                    break
                t_now = t_next
                z1_old, z2_old = (z1, z2)
                if e_type == 0:
                    z1 = min(z1 + 1, Z)
                elif e_type == 1:
                    z2 = min(z2 + 1, Z)
                elif e_type == 2:
                    z1 = max(z1 - 1, 1)
                elif e_type == 3:
                    z2 = max(z2 - 1, 1)
                ask_moved = e_type == 2 and z1 < z1_old and (z1 == 0)
                bid_moved = e_type == 3 and z2 < z2_old and (z2 == 0)
                if not path_moved:
                    if z1 < z1_init:
                        path_moved = True
                        path_up_first = True
                        moved_count += 1
                    elif z2 <= 0:
                        path_moved = True
                        moved_count += 1
            if path_up_first:
                ask_up_first += 1
        p_up = float(ask_up_first / max(moved_count, 1))
        p_moved = float(moved_count / n_paths)
        return (p_up, p_moved)

def run_hawkes_validation(hawkes_params: dict, kbe_table: ProbabilityTable, emp_results: dict, ticker: str, n_mc: int=1000, T: float=5.0, T_burnin: float=2.0, verbose: bool=True) -> dict:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'HAWKES VALIDATION — {ticker}')
        print(f'  n_mc={n_mc}  T={T}s  T_burnin={T_burnin}s')
        print(f"{'=' * 60}")
    results = {'ticker': ticker}
    for regime in [1, 2]:
        rk = f'R{regime}'
        mu = hawkes_params[f'{rk}_mu'].astype(float)
        alpha = hawkes_params[f'{rk}_alpha'].astype(float)
        beta = np.where(hawkes_params[f'{rk}_beta'] > 0, hawkes_params[f'{rk}_beta'], 1.0).astype(float)
        mu = np.where(np.isfinite(mu) & (mu >= 0), mu, 0.001)
        alpha = np.where(np.isfinite(alpha) & (alpha >= 0), alpha, 0.0)
        sim = HawkesLOBSimulator(mu, alpha, beta, T_burnin=T_burnin)
        mc_surf = np.zeros((D_GRID, D_GRID))
        p_moved = np.zeros((D_GRID, D_GRID))
        t0 = time.time()
        for i, z1 in enumerate(range(1, D_GRID + 1)):
            for j, z2 in enumerate(range(1, D_GRID + 1)):
                p_up, pm = sim.simulate_batch(z1, z2, T, n_mc)
                mc_surf[i, j] = p_up
                p_moved[i, j] = pm
            if verbose:
                print(f'  {rk} z1={z1}: mean P(up)={mc_surf[i].mean():.3f}  p_moved={p_moved[i].mean():.3f}  ({time.time() - t0:.1f}s)')
        results[f'hawkes_mc_{rk}'] = mc_surf
        results[f'p_moved_{rk}'] = p_moved
        kbe_surf = kbe_table.R1 if regime == 1 else kbe_table.R2
        emp_surf = emp_results.get(f'emp_{rk}', np.full((D_GRID, D_GRID), np.nan))
        mask = np.isfinite(emp_surf) & np.isfinite(kbe_surf) & np.isfinite(mc_surf)
        mask[:1, :] = False
        mask[:, :1] = False
        if mask.sum() >= 4:
            kbe_mae = float(np.abs(kbe_surf[mask] - emp_surf[mask]).mean())
            hawkes_mae = float(np.abs(mc_surf[mask] - emp_surf[mask]).mean())
            corr_kbe = float(np.corrcoef(kbe_surf[mask], emp_surf[mask])[0, 1])
            corr_hk = float(np.corrcoef(mc_surf[mask], emp_surf[mask])[0, 1])
            if kbe_mae > 1e-06:
                gap_closure = (kbe_mae - hawkes_mae) / kbe_mae * 100
            else:
                gap_closure = 0.0
            results[f'kbe_mae_{rk}'] = kbe_mae
            results[f'hawkes_mae_{rk}'] = hawkes_mae
            results[f'gap_closure_{rk}'] = gap_closure
            results[f'corr_kbe_{rk}'] = corr_kbe
            results[f'corr_hawkes_{rk}'] = corr_hk
            results[f'n_cells_{rk}'] = int(mask.sum())
            if verbose:
                direction = 'CLOSES' if gap_closure > 0 else 'WIDENS'
                print(f'\n  {rk} GAP CLOSURE:')
                print(f'    KBE vs Emp MAE    = {kbe_mae:.4f}')
                print(f'    Hawkes vs Emp MAE = {hawkes_mae:.4f}')
                print(f'    Gap closure       = {gap_closure:+.1f}%  [{direction}]')
                print(f'    Corr(KBE, Emp)    = {corr_kbe:.4f}')
                print(f'    Corr(Hawkes, Emp) = {corr_hk:.4f}')
        else:
            results[f'gap_closure_{rk}'] = float('nan')
            if verbose:
                print(f'  {rk}: insufficient empirical cells ({mask.sum()}) for gap closure')
    return results

def hawkes_summary_table(all_results: Dict[str, dict]) -> pd.DataFrame:
    rows = []
    for ticker, res in all_results.items():
        row = {'ticker': ticker}
        for regime in [1, 2]:
            rk = f'R{regime}'
            row[f'kbe_mae_{rk}'] = res.get(f'kbe_mae_{rk}', np.nan)
            row[f'hawkes_mae_{rk}'] = res.get(f'hawkes_mae_{rk}', np.nan)
            row[f'gap_closure_{rk}'] = res.get(f'gap_closure_{rk}', np.nan)
            row[f'corr_kbe_{rk}'] = res.get(f'corr_kbe_{rk}', np.nan)
            row[f'corr_hawkes_{rk}'] = res.get(f'corr_hawkes_{rk}', np.nan)
        rows.append(row)
    return pd.DataFrame(rows)
if __name__ == '__main__':
    print('Hawkes validation module loaded. Run via run_pipeline.py.')