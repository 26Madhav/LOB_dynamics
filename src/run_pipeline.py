import argparse
import os
import sys
import time
import warnings
import json
import numpy as np
import pandas as pd
from pathlib import Path
warnings.filterwarnings('ignore')
SRC_DIR = Path(__file__).parent
sys.path.insert(0, str(SRC_DIR))
DATA_DIR = SRC_DIR.parent / 'data'
RESULTS_DIR = SRC_DIR.parent / 'results'
FIGURES_DIR = SRC_DIR.parent / 'figures' / 'publication'

def parse_args():
    p = argparse.ArgumentParser(description='LOB-2 Research Pipeline')
    p.add_argument('--tickers', default='all', help="Comma-separated tickers or 'all'. E.g. 'INTC,MSFT'")
    p.add_argument('--fast', action='store_true', help='Fast mode: fewer MC/bootstrap replications')
    p.add_argument('--skip_hawkes', action='store_true')
    p.add_argument('--skip_bootstrap', action='store_true')
    p.add_argument('--skip_economic', action='store_true')
    p.add_argument('--n_mc', type=int, default=None, help='MC replications per state (default: 1000, fast: 200)')
    p.add_argument('--n_boot', type=int, default=None, help='Bootstrap replications (default: 1000, fast: 100)')
    p.add_argument('--n_mc_hawkes', type=int, default=None, help='Hawkes MC paths per state (default: 500, fast: 100)')
    return p.parse_args()

def main():
    args = parse_args()
    t_total = time.time()
    from data_loader import TICKER_TO_DIR
    ALL_TICKERS = list(TICKER_TO_DIR.keys())
    if args.tickers.lower() == 'all':
        tickers = ALL_TICKERS
    else:
        tickers = [t.strip().upper() for t in args.tickers.split(',')]
    n_mc = args.n_mc or (200 if args.fast else 1000)
    n_boot = args.n_boot or (100 if args.fast else 1000)
    n_mc_hk = args.n_mc_hawkes or (100 if args.fast else 500)
    n_boot_econ = 100 if args.fast else 500
    print('=' * 70)
    print('LOB-2 RESEARCH PIPELINE')
    print('=' * 70)
    print(f"  Tickers     : {', '.join(tickers)}")
    print(f'  Fast mode   : {args.fast}')
    print(f'  MC reps     : {n_mc}')
    print(f'  Bootstrap   : {n_boot}')
    print(f'  Hawkes MC   : {n_mc_hk}')
    print(f"  Hawkes      : {('SKIPPED' if args.skip_hawkes else 'YES')}")
    print(f"  Bootstrap   : {('SKIPPED' if args.skip_bootstrap else 'YES')}")
    print(f"  Economic    : {('SKIPPED' if args.skip_economic else 'YES')}")
    print(f'\n  Results dir : {RESULTS_DIR}')
    print(f'  Figures dir : {FIGURES_DIR}')
    print('=' * 70)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    os.makedirs(FIGURES_DIR, exist_ok=True)
    print(f"\n{'─' * 70}")
    print('STEP 1/12 — Loading LOBSTER data')
    print(f"{'─' * 70}")
    t0 = time.time()
    from data_loader import load_all_tickers
    all_lob = load_all_tickers(tickers=tickers, verbose=False)
    summary_rows = []
    for ticker, lob in all_lob.items():
        s = lob.summary
        summary_rows.append({'Ticker': ticker, 'Events': f"{s['total_events']:,}", 'R1 frac': f"{s['regime1_frac']:.1%}", 'R2 frac': f"{s['regime2_frac']:.1%}", 'Tick ($)': f'{lob.tick_size / 10000:.4f}', 'MktFrac R1': f'{lob.mkt_frac_R1:.4f}', 'MktFrac R2': f'{lob.mkt_frac_R2:.4f}'})
    summary_df = pd.DataFrame(summary_rows)
    print(f'\n{summary_df.to_string(index=False)}')
    summary_df.to_csv(RESULTS_DIR / 'data_summary.csv', index=False)
    print(f'\n  Done in {time.time() - t0:.1f}s')
    print(f"\n{'─' * 70}")
    print('STEP 2/12 — Calibrating Poisson rate matrices')
    print(f"{'─' * 70}")
    t0 = time.time()
    from calibration import calibrate_all, rate_summary_table
    all_params = calibrate_all(all_lob, output_dir=str(RESULTS_DIR), verbose=False)
    rate_tbl = rate_summary_table(all_params)
    rate_tbl.to_csv(RESULTS_DIR / 'rate_summary.csv', index=False)
    print(f"\n{rate_tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
    print(f'\n  Done in {time.time() - t0:.1f}s')
    print(f"\n{'─' * 70}")
    print('STEP 3/12 — Solving KBE (probability surfaces)')
    print(f"{'─' * 70}")
    t0 = time.time()
    from kbe_engine import run_kbe_all, kbe_summary_table
    all_tables = run_kbe_all(all_params, output_dir=str(RESULTS_DIR), verbose=False)
    kbe_tbl = kbe_summary_table(all_tables)
    kbe_tbl.to_csv(RESULTS_DIR / 'kbe_summary.csv', index=False)
    print(f"\n{kbe_tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
    print(f'\n  Done in {time.time() - t0:.1f}s')
    print(f"\n{'─' * 70}")
    print(f'STEP 4/12 — Monte Carlo validation (n_mc={n_mc})')
    print(f"{'─' * 70}")
    t0 = time.time()
    from validation import run_validation_all
    all_val_dfs = run_validation_all(all_params, all_tables, all_lob, n_mc=n_mc, output_dir=str(RESULTS_DIR), verbose=False)
    print(f'\n  Done in {time.time() - t0:.1f}s')
    print(f"\n{'─' * 70}")
    print('STEP 5/12 — Empirical surface summary')
    print(f"{'─' * 70}")
    for ticker, df in all_val_dfs.items():
        for regime in [1, 2]:
            sub = df[(df['regime'] == regime) & df['Empirical'].notna()]
            n_pop = len(sub)
            print(f"  {ticker} R{regime}: {n_pop}/36 cells with empirical data  mean_n={sub['Emp_n'].mean():.0f}")
    all_boot = {}
    if not args.skip_bootstrap:
        print(f"\n{'─' * 70}")
        print(f'STEP 6/12 — Block bootstrap (n_boot={n_boot})')
        print(f"{'─' * 70}")
        t0 = time.time()
        from bootstrap import run_bootstrap_all
        all_boot = run_bootstrap_all(all_lob, n_boot=n_boot, output_dir=str(RESULTS_DIR), verbose=True)
        boot_rows = []
        for ticker, res in all_boot.items():
            boot_rows.append({'ticker': ticker, 'mean_deltaP': res.mean_point, 'CI_lo': res.mean_ci_lower, 'CI_hi': res.mean_ci_upper, 'frac_neg': res.frac_neg_point, 'perm_pval': res.frac_neg_p_val, 'n_sig_cells': int(res.significant_cells().sum())})
        boot_df = pd.DataFrame(boot_rows)
        boot_df.to_csv(RESULTS_DIR / 'bootstrap_summary.csv', index=False)
        print(f"\n{boot_df.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
        print(f'\n  Done in {time.time() - t0:.1f}s')
    else:
        print('STEP 6/12 — Bootstrap SKIPPED')
    all_econ = {}
    if not args.skip_economic:
        print(f"\n{'─' * 70}")
        print(f'STEP 7/12 — Economic analysis (n_boot={n_boot_econ})')
        print(f"{'─' * 70}")
        t0 = time.time()
        from economic_analysis import run_economic_all, economic_summary_table
        all_econ = run_economic_all(all_tables, all_lob, n_boot=n_boot_econ, verbose=True)
        econ_tbl = economic_summary_table(all_econ)
        econ_tbl.to_csv(RESULTS_DIR / 'economic_summary.csv', index=False)
        print(f"\n  Economic summary:\n{econ_tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}')}")
        print(f'\n  Done in {time.time() - t0:.1f}s')
    else:
        print('STEP 7/12 — Economic analysis SKIPPED')
    all_hawkes_streams = {}
    all_hawkes_params = {}
    all_hawkes_results = {}
    if not args.skip_hawkes:
        print(f"\n{'─' * 70}")
        print('STEP 8/12 — Hawkes stream extraction')
        print(f"{'─' * 70}")
        t0 = time.time()
        from hawkes_data_loader import extract_hawkes_streams
        for ticker, lob in all_lob.items():
            streams = extract_hawkes_streams(lob, output_dir=str(RESULTS_DIR / ticker), verbose=False)
            all_hawkes_streams[ticker] = streams
        print(f'  Done in {time.time() - t0:.1f}s')
        print(f"\n{'─' * 70}")
        print('STEP 9/12 — Hawkes calibration')
        print(f"{'─' * 70}")
        t0 = time.time()
        from hawkes_calibration import calibrate_hawkes
        for ticker, streams in all_hawkes_streams.items():
            print(f'\n  Calibrating Hawkes — {ticker}...')
            params = calibrate_hawkes(streams, ticker, output_dir=str(RESULTS_DIR / ticker), verbose=False)
            all_hawkes_params[ticker] = params
        print(f'\n  Done in {time.time() - t0:.1f}s')
        print(f"\n{'─' * 70}")
        print(f'STEP 10/12 — Hawkes validation (n_mc={n_mc_hk})')
        print(f"{'─' * 70}")
        t0 = time.time()
        from hawkes_validation import run_hawkes_validation, hawkes_summary_table
        from validation import compute_empirical_surface
        for ticker in all_lob:
            if ticker not in all_hawkes_params:
                continue
            lob = all_lob[ticker]
            emp_res = compute_empirical_surface(lob, verbose=False)
            result = run_hawkes_validation(hawkes_params=all_hawkes_params[ticker], kbe_table=all_tables[ticker], emp_results=emp_res, ticker=ticker, n_mc=n_mc_hk, T=5.0, T_burnin=2.0, verbose=True)
            all_hawkes_results[ticker] = result
        hk_tbl = hawkes_summary_table(all_hawkes_results)
        hk_tbl.to_csv(RESULTS_DIR / 'hawkes_summary.csv', index=False)
        print(f'\n  Hawkes Gap Closure Summary:')
        print(hk_tbl.to_string(index=False, float_format=lambda x: f'{x:.4f}'))
        print(f'\n  Done in {time.time() - t0:.1f}s')
    else:
        print('STEPS 8-10/12 — Hawkes SKIPPED')
    print(f"\n{'─' * 70}")
    print('STEP 11/12 — Generating publication figures')
    print(f"{'─' * 70}")
    t0 = time.time()
    from plotting import generate_all_figures
    fig_paths = generate_all_figures(all_lob=all_lob, all_params=all_params, all_tables=all_tables, all_boot=all_boot, all_econ=all_econ, all_val_dfs=all_val_dfs, all_hawkes_params=all_hawkes_params, all_hawkes_results=all_hawkes_results, output_dir=str(FIGURES_DIR), verbose=True)
    print(f'\n  Done in {time.time() - t0:.1f}s')
    print(f"\n{'─' * 70}")
    print('STEP 12/12 — Writing LaTeX summary tables')
    print(f"{'─' * 70}")
    _write_latex_tables(all_lob, all_tables, all_boot, all_econ, all_hawkes_results)
    elapsed = time.time() - t_total
    print(f"\n{'=' * 70}")
    print('PIPELINE COMPLETE')
    print(f"{'=' * 70}")
    print(f'  Total time    : {elapsed / 60:.1f} min')
    print(f"  Tickers       : {', '.join(tickers)}")
    print(f'  Results dir   : {RESULTS_DIR}')
    print(f'  Figures dir   : {FIGURES_DIR}')
    print(f'  Figures saved : {len(fig_paths)}')
    print()
    return {'all_lob': all_lob, 'all_params': all_params, 'all_tables': all_tables, 'all_val_dfs': all_val_dfs, 'all_boot': all_boot, 'all_econ': all_econ, 'all_hawkes_params': all_hawkes_params, 'all_hawkes_results': all_hawkes_results, 'fig_paths': fig_paths}

def _write_latex_tables(all_lob, all_tables, all_boot, all_econ, all_hawkes_results):
    tickers = list(all_lob.keys())
    lines = []
    lines.append('\\begin{table}[ht]')
    lines.append('\\centering')
    lines.append('\\caption{Cross-Sectional Results: Spread Effect and Economic Significance}')
    lines.append('\\label{tab:cross_section}')
    lines.append('\\begin{tabular}{l' + 'c' * len(tickers) + '}')
    lines.append('\\hline\\hline')
    lines.append('  & ' + ' & '.join(tickers) + ' \\\\')
    lines.append('\\hline')
    row = 'Mean $\\Delta P$'
    for ticker in tickers:
        t = all_tables.get(ticker)
        if t:
            dp = t.diff.mean()
            row += f' & {dp:+.4f}'
        else:
            row += ' & —'
    lines.append(row + ' \\\\')
    row = 'Frac($\\Delta P < 0$)'
    for ticker in tickers:
        t = all_tables.get(ticker)
        if t:
            frac = (t.diff < 0).mean()
            pval = all_boot.get(ticker, None)
            p = pval.frac_neg_p_val if pval else float('nan')
            star = '^{**}' if p < 0.01 else '^{*}' if p < 0.05 else ''
            row += f' & {frac:.1%}{star}'
        else:
            row += ' & —'
    lines.append(row + ' \\\\')
    row = 'Dir. Acc. R1 (\\%)'
    for ticker in tickers:
        da = all_econ.get(ticker, {}).get('directional_acc', {}).get('R1')
        if da:
            p = da['p_value_vs_50']
            star = '^{**}' if p < 0.01 else '^{*}' if p < 0.05 else ''
            row += f" & {da['hit_rate']:.1%}{star}"
        else:
            row += ' & —'
    lines.append(row + ' \\\\')
    row = 'Hawkes Closure R1 (\\%)'
    for ticker in tickers:
        gc = all_hawkes_results.get(ticker, {}).get('gap_closure_R1', np.nan)
        if np.isfinite(gc):
            row += f' & {gc:.1f}'
        else:
            row += ' & —'
    lines.append(row + ' \\\\')
    lines.append('\\hline')
    lines.append('$^{*}p<0.05$, $^{**}p<0.01$ & \\multicolumn{' + str(len(tickers)) + '}{l}{vs.\\ 50\\% baseline or $\\Delta P=0$} \\\\')
    lines.append('\\hline\\hline')
    lines.append('\\end{tabular}')
    lines.append('\\end{table}')
    out = RESULTS_DIR / 'table_cross_section.tex'
    with open(out, 'w') as f:
        f.write('\n'.join(lines))
    print(f'  LaTeX table saved → {out}')
if __name__ == '__main__':
    main()