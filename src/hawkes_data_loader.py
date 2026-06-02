import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, Optional
import os
from data_loader import LOBData, SHARE_UNIT
STREAM_NAMES = ['sell_submit', 'buy_submit', 'sell_cancel', 'buy_cancel']
CLASS_TO_IDX = {'lambda_minus': 0, 'lambda_plus': 1, 'C_minus': 2, 'C_plus': 3}
N_TYPES = 4
N_DEPTHS = 10
XI_BINS = 6
XI_EDGES = np.array([0, 1, 3, 6, 11, 21, np.inf])
BETA_APPROX = 10.0

def compute_excitement_bins(times: np.ndarray, beta: float=BETA_APPROX) -> np.ndarray:
    n = len(times)
    if n == 0:
        return np.array([], dtype=int)
    A = np.zeros(n)
    for i in range(1, n):
        A[i] = np.exp(-beta * (times[i] - times[i - 1])) * (1.0 + A[i - 1])
    return np.digitize(A, XI_EDGES[1:]).clip(0, XI_BINS - 1).astype(int)

def extract_hawkes_streams(lob_data: LOBData, output_dir: Optional[str]=None, verbose: bool=True) -> Dict[str, np.ndarray]:
    if verbose:
        print(f"\n{'=' * 60}")
        print(f'HAWKES STREAM EXTRACTION — {lob_data.ticker}')
        print(f"{'=' * 60}")
    df = lob_data.events.copy()
    df['depth'] = (df['asksz1'].where(df['direction'] == -1, df['bidsz1']) / SHARE_UNIT).round().clip(1, N_DEPTHS).astype(int)
    df['ask_depth'] = (df['asksz1'] / SHARE_UNIT).round().clip(1, N_DEPTHS).astype(int)
    df['bid_depth'] = (df['bidsz1'] / SHARE_UNIT).round().clip(1, N_DEPTHS).astype(int)
    arrays = {}
    T_day = float(lob_data.total_time)
    for regime in [1, 2]:
        regime_df = df[df['regime'] == regime].copy()
        for ti, stream in enumerate(STREAM_NAMES):
            class_map = {'sell_submit': 'lambda_minus', 'buy_submit': 'lambda_plus', 'sell_cancel': 'C_minus', 'buy_cancel': 'C_plus'}
            ev_class = class_map[stream]
            stream_df = regime_df[regime_df['event_class'] == ev_class].copy()
            stream_df = stream_df.sort_values('time')
            if stream in ('sell_submit', 'sell_cancel'):
                stream_df['d'] = stream_df['ask_depth']
            else:
                stream_df['d'] = stream_df['bid_depth']
            all_times = stream_df['time'].values
            xi_global = compute_excitement_bins(all_times, beta=BETA_APPROX)
            for di in range(1, N_DEPTHS + 1):
                depth_mask = stream_df['d'].values == di
                times_d = all_times[depth_mask]
                xi_d = xi_global[depth_mask]
                key_prefix = f'R{regime}_type{ti}_z{di}'
                if len(times_d) > 0:
                    arrays[f'{key_prefix}_times'] = times_d
                    arrays[f'{key_prefix}_xi'] = xi_d
                    arrays[f'{key_prefix}_T'] = np.array([T_day])
                else:
                    arrays[f'{key_prefix}_times'] = np.array([])
                    arrays[f'{key_prefix}_xi'] = np.array([], dtype=int)
                    arrays[f'{key_prefix}_T'] = np.array([T_day])
        if verbose:
            n_ev = len(regime_df)
            print(f'  R{regime}: {n_ev:,} events → streams extracted')
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, f'{lob_data.ticker}_hawkes_streams.npz')
        np.savez(out_path, **{k: v for k, v in arrays.items()})
        if verbose:
            print(f'  Saved → {out_path}')
    return arrays
if __name__ == '__main__':
    import sys
    sys.path.insert(0, str(Path(__file__).parent))
    from data_loader import load_lobster
    lob = load_lobster('INTC', verbose=False)
    streams = extract_hawkes_streams(lob, verbose=True)
    print(f'\nExtracted {len(streams)} stream arrays')