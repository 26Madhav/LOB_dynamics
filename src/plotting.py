import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.ticker as mticker
from matplotlib.colors import TwoSlopeNorm, BoundaryNorm
from pathlib import Path
import os
import warnings
warnings.filterwarnings('ignore')
STYLE = {'font.family': 'serif', 'font.serif': ['Times New Roman', 'Palatino Linotype', 'Palatino', 'Georgia', 'DejaVu Serif'], 'font.size': 10, 'axes.titlesize': 11, 'axes.labelsize': 10, 'xtick.labelsize': 9, 'ytick.labelsize': 9, 'legend.fontsize': 8, 'legend.framealpha': 0.85, 'figure.dpi': 150, 'savefig.dpi': 300, 'savefig.bbox': 'tight', 'axes.spines.top': False, 'axes.spines.right': False, 'axes.grid': True, 'grid.alpha': 0.25, 'grid.linewidth': 0.5, 'lines.linewidth': 1.8, 'patch.linewidth': 0.8}
COLORS = {'R1': '#0072B2', 'R2': '#D55E00', 'hawkes': '#009E73', 'empirical': '#CC79A7', 'neutral': '#999999', 'baseline': '#E69F00', 'diff_pos': '#D55E00', 'diff_neg': '#0072B2', 'AAPL': '#0072B2', 'AMZN': '#D55E00', 'GOOG': '#009E73', 'INTC': '#CC79A7', 'MSFT': '#F0E442'}
TICKER_COLORS = [COLORS['AAPL'], COLORS['AMZN'], COLORS['GOOG'], COLORS['INTC'], COLORS['MSFT']]
TICK_LABELS = [str(i) for i in range(1, 7)]
TICKERS = ['AAPL', 'AMZN', 'GOOG', 'INTC', 'MSFT']

def _apply_style():
    plt.rcParams.update(STYLE)

def _savefig(fig, path, verbose=True):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=300, bbox_inches='tight', facecolor='white')
    if verbose:
        print(f'  Saved → {path}')
    plt.close(fig)

def fig1_spread_distribution(all_lob, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_lob]
    n = len(tickers)
    fig, axes = plt.subplots(1, n, figsize=(3 * n, 3.5), sharey=False)
    if n == 1:
        axes = [axes]
    fig.suptitle('Spread Distribution by Ticker — LOBSTER Level 5, June 21 2012', fontsize=11, fontweight='bold', y=1.02)
    for ax, ticker in zip(axes, tickers):
        lob = all_lob[ticker]
        s = lob.summary['spread_dist']
        spreads = sorted(s.keys())[:12]
        counts = [s[k] for k in spreads]
        total = sum(counts)
        fracs = [c / total for c in counts]
        color = COLORS.get(ticker, COLORS['neutral'])
        bars = ax.bar(spreads, [f * 100 for f in fracs], color=color, alpha=0.85, edgecolor='white', linewidth=0.5)
        r1_frac = lob.summary['regime1_frac']
        ax.axvline(1.5, color='black', lw=0.8, ls='--', alpha=0.5)
        ax.text(0.98, 0.95, f'R1={r1_frac:.0%}', transform=ax.transAxes, ha='right', va='top', fontsize=7, color=COLORS['R1'], fontweight='bold')
        ax.text(0.98, 0.85, f'R2={1 - r1_frac:.0%}', transform=ax.transAxes, ha='right', va='top', fontsize=7, color=COLORS['R2'], fontweight='bold')
        tick = lob.tick_size / 10000
        ax.set_title(f'{ticker}\ntick=${tick:.4f}', fontsize=9)
        ax.set_xlabel('Spread (ticks)')
        ax.set_ylabel('Frequency (%)' if ax == axes[0] else '')
        ax.set_xticks(spreads[:8])
        ax.yaxis.set_major_formatter(mticker.FormatStrFormatter('%.0f%%'))
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig1_spread_distribution.pdf')
    _savefig(fig, path, verbose)
    _savefig(plt.gcf() if False else fig, path.replace('.pdf', '.png'), verbose=False)
    return path

def fig2_kbe_surfaces(all_tables, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_tables]
    n = len(tickers)
    fig, axes = plt.subplots(n, 3, figsize=(12, 2.8 * n))
    if n == 1:
        axes = axes[None, :]
    fig.suptitle('$P(\\text{ask}\\uparrow)$ by Spread Regime — KBE Solutions', fontsize=12, fontweight='bold', y=1.01)
    for row, ticker in enumerate(tickers):
        t = all_tables[ticker]
        vmin = min(t.R1.min(), t.R2.min())
        vmax = max(t.R1.max(), t.R2.max())
        abs_max_diff = max(abs(t.diff.max()), abs(t.diff.min()))
        configs = [(t.R1, f'R1 (spread=1)', 'Blues', vmin, vmax), (t.R2, f'R2 (spread≥2)', 'Blues', vmin, vmax), (t.diff, '$\\Delta P = P_{R2} - P_{R1}$', 'RdBu_r', -abs_max_diff, abs_max_diff)]
        for col, (surf, title, cmap, lo, hi) in enumerate(configs):
            ax = axes[row, col]
            im = ax.imshow(surf.T, cmap=cmap, vmin=lo, vmax=hi, aspect='auto', origin='lower', extent=[0.5, 6.5, 0.5, 6.5])
            for i in range(6):
                for j in range(6):
                    v = surf[i, j]
                    if col < 2:
                        c = 'white' if v > 0.7 or v < 0.3 else 'black'
                    else:
                        c = 'white' if abs(v) > abs_max_diff * 0.5 else 'black'
                    ax.text(i + 1, j + 1, f'{v:.2f}', ha='center', va='center', fontsize=5.5, color=c)
            cb = plt.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
            cb.ax.tick_params(labelsize=7)
            ax.set_xticks(range(1, 7))
            ax.set_yticks(range(1, 7))
            ax.set_xticklabels(TICK_LABELS, fontsize=7)
            ax.set_yticklabels(TICK_LABELS, fontsize=7)
            ax.set_xlabel('Ask depth $z_1$', fontsize=8)
            if col == 0:
                ax.set_ylabel(f'{ticker}\n' + 'Bid depth $z_2$', fontsize=8)
            else:
                ax.set_ylabel('Bid depth $z_2$', fontsize=8)
            ax.set_title(title, fontsize=9, pad=3)
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig2_kbe_surfaces.pdf')
    _savefig(fig, path, verbose)
    return path

def fig3_delta_P_bootstrap(all_tables, all_boot, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_tables and t in all_boot]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes_flat = axes.flatten()
    fig.suptitle('Spread Effect $\\Delta P = P_{R2} - P_{R1}$ with 95% Bootstrap CIs\nBlock bootstrap (10-min blocks)', fontsize=11, fontweight='bold')
    for ax_idx, ticker in enumerate(tickers[:6]):
        ax = axes_flat[ax_idx]
        t = all_tables[ticker]
        boot = all_boot[ticker]
        diff = t.diff.flatten()
        ci_lo = boot.ci_lower.flatten()
        ci_hi = boot.ci_upper.flatten()
        x = np.arange(len(diff))
        order = np.argsort(diff)
        diff, ci_lo, ci_hi = (diff[order], ci_lo[order], ci_hi[order])
        sig = (ci_lo > 0) | (ci_hi < 0)
        colors = np.where(sig, np.where(diff > 0, COLORS['R2'], COLORS['R1']), COLORS['neutral'])
        ax.fill_between(x, ci_lo, ci_hi, alpha=0.2, color=COLORS['neutral'], label='95% CI')
        for xi, (d, c, s) in enumerate(zip(diff, colors, sig)):
            ax.plot(xi, d, 'o', color=c, ms=4 if s else 3, alpha=1.0 if s else 0.5)
        ax.axhline(0, color='black', lw=0.8, ls='--', alpha=0.7)
        ax.set_title(f'{ticker}\nmean ΔP={t.diff.mean():+.4f}  frac(ΔP<0)={boot.frac_neg_point:.0%}  p={boot.frac_neg_p_val:.3f}', fontsize=8)
        ax.set_xlabel('State (z1,z2) sorted by ΔP', fontsize=8)
        ax.set_ylabel('$\\Delta P$', fontsize=8)
        ax.set_xlim(-0.5, len(diff) - 0.5)
        if ax_idx == 0:
            from matplotlib.lines import Line2D
            legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['R2'], ms=5, label='Sig. ΔP>0'), Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['R1'], ms=5, label='Sig. ΔP<0'), Line2D([0], [0], marker='o', color='w', markerfacecolor=COLORS['neutral'], ms=4, label='Not sig.')]
            ax.legend(handles=legend_elements, fontsize=7, loc='upper left')
    for ax in axes_flat[len(tickers):]:
        ax.set_visible(False)
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig3_deltaP_bootstrap.pdf')
    _savefig(fig, path, verbose)
    return path

def fig4_directional_accuracy(all_econ, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_econ]
    fig, ax = plt.subplots(figsize=(8, 4.5))
    fig.suptitle('Directional Accuracy: KBE Model vs Naive 50\\% Baseline\n95% Bootstrap Confidence Intervals', fontsize=11, fontweight='bold')
    x = np.arange(len(tickers))
    w = 0.35
    baseline = 0.5
    r1_hit, r1_lo, r1_hi = ([], [], [])
    r2_hit, r2_lo, r2_hi = ([], [], [])
    for ticker in tickers:
        da = all_econ[ticker]['directional_acc']
        for lst_h, lst_lo, lst_hi, rk in [(r1_hit, r1_lo, r1_hi, 'R1'), (r2_hit, r2_lo, r2_hi, 'R2')]:
            r = da.get(rk)
            if r:
                lst_h.append(r['hit_rate'])
                lst_lo.append(r['hit_rate'] - r['ci_lower'])
                lst_hi.append(r['ci_upper'] - r['hit_rate'])
            else:
                lst_h.append(np.nan)
                lst_lo.append(0)
                lst_hi.append(0)
    ax.axhline(baseline, color='black', ls='--', lw=1.2, alpha=0.7, label='Baseline (50%)')
    bars1 = ax.bar(x - w / 2, r1_hit, w, color=COLORS['R1'], alpha=0.85, label='R1 (spread=1)', edgecolor='white')
    bars2 = ax.bar(x + w / 2, r2_hit, w, color=COLORS['R2'], alpha=0.85, label='R2 (spread≥2)', edgecolor='white')
    ax.errorbar(x - w / 2, r1_hit, yerr=[r1_lo, r1_hi], fmt='none', ecolor='black', capsize=4, lw=1.2)
    ax.errorbar(x + w / 2, r2_hit, yerr=[r2_lo, r2_hi], fmt='none', ecolor='black', capsize=4, lw=1.2)
    for xi, ticker in enumerate(tickers):
        da = all_econ[ticker]['directional_acc']
        for offset, rk in [(-w / 2, 'R1'), (w / 2, 'R2')]:
            r = da.get(rk)
            if r and (not np.isnan(r['hit_rate'])):
                pval = r['p_value_vs_50']
                star = '**' if pval < 0.01 else '*' if pval < 0.05 else ''
                if star:
                    ax.text(xi + offset, r['hit_rate'] + r['ci_upper'] - r['hit_rate'] + 0.005, star, ha='center', fontsize=9, color='black')
    ax.set_xticks(x)
    ax.set_xticklabels(tickers)
    ax.set_ylabel('Hit Rate')
    ax.set_ylim(0.42, 0.7)
    ax.yaxis.set_major_formatter(mticker.PercentFormatter(1.0))
    ax.legend(loc='upper right', fontsize=8)
    ax.text(0.02, 0.02, '* p<0.05   ** p<0.01  (vs 50% baseline)', transform=ax.transAxes, fontsize=7, color='grey')
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig4_directional_accuracy.pdf')
    _savefig(fig, path, verbose)
    return path

def fig5_log_score(all_econ, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_econ]
    fig, ax = plt.subplots(figsize=(8, 4))
    fig.suptitle('Log-Score Improvement Over Naive Baseline $(\\log 0.5 \\approx -0.693)$', fontsize=11, fontweight='bold')
    x = np.arange(len(tickers))
    w = 0.35
    r1_impr, r2_impr = ([], [])
    for ticker in tickers:
        ls = all_econ[ticker]['log_score']
        r1_impr.append(ls.get('R1', {}).get('improvement', np.nan))
        r2_impr.append(ls.get('R2', {}).get('improvement', np.nan))
    ax.axhline(0, color='black', lw=0.8, ls='-', alpha=0.4)
    ax.bar(x - w / 2, r1_impr, w, color=COLORS['R1'], alpha=0.85, label='R1', edgecolor='white')
    ax.bar(x + w / 2, r2_impr, w, color=COLORS['R2'], alpha=0.85, label='R2', edgecolor='white')
    ax.set_xticks(x)
    ax.set_xticklabels(tickers)
    ax.set_ylabel('$\\overline{\\log P(\\text{actual})} - \\log(0.5)$')
    ax.legend()
    ax.text(0.02, 0.96, 'Positive = model better calibrated than uniform prediction', transform=ax.transAxes, fontsize=7, va='top', color='grey')
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig5_log_score.pdf')
    _savefig(fig, path, verbose)
    return path

def fig6_rate_matrices(all_params, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_params]
    order_types = [('beta', 'Buy submissions $\\beta$', COLORS['R1']), ('alpha', 'Sell submissions $\\alpha$', COLORS['R2']), ('gamma', 'Buy cancels $\\gamma$', COLORS['hawkes']), ('mu', 'Sell cancels $\\mu$', COLORS['empirical'])]
    levels = np.arange(6)
    fig, axes = plt.subplots(len(tickers), 4, figsize=(14, 2.5 * len(tickers)))
    if len(tickers) == 1:
        axes = axes[None, :]
    fig.suptitle('Order-Flow Rate Profiles: R1 vs R2 by Ticker\nRates summed over order sizes; x-axis = price level from best quote', fontsize=11, fontweight='bold')
    for row, ticker in enumerate(tickers):
        p = all_params[ticker]
        for col, (key, label, color) in enumerate(order_types):
            ax = axes[row, col]
            r1_m = p.R1.__dict__[key]
            r2_m = p.R2.__dict__[key]
            r1_lev = r1_m.sum(axis=0)[:6]
            r2_lev = r2_m.sum(axis=0)[:6]
            ax.plot(levels, r1_lev, 'o-', color=COLORS['R1'], lw=1.5, ms=4, label='R1' if row == 0 else None)
            ax.plot(levels, r2_lev, 's--', color=COLORS['R2'], lw=1.5, ms=4, alpha=0.9, label='R2' if row == 0 else None)
            ax.fill_between(levels, r1_lev, r2_lev, alpha=0.1, color=color)
            if row == 0:
                ax.set_title(label, fontsize=9)
                ax.legend(fontsize=7, loc='upper right')
            if col == 0:
                ax.set_ylabel(f'{ticker}\n' + 'Rate (s$^{-1}$)', fontsize=8)
            ax.set_xlabel('Level' if row == len(tickers) - 1 else '', fontsize=8)
            ax.set_xticks(levels)
            ax.set_xticklabels([f'L{k}' for k in levels], fontsize=7)
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig6_rate_matrices.pdf')
    _savefig(fig, path, verbose)
    return path

def fig7_hawkes(all_hawkes_params, all_hawkes_results, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_hawkes_results]
    stream_names = ['sell_sub', 'buy_sub', 'sell_can', 'buy_can']
    n = len(tickers)
    fig = plt.figure(figsize=(14, 8))
    gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)
    fig.suptitle('Hawkes Process Results: Branching Ratios and Gap Closure\nUnified Narrative: Self-Excitation Explains KBE–Empirical Gap', fontsize=11, fontweight='bold')
    ax_br = fig.add_subplot(gs[0, 0])
    x = np.arange(4)
    w = 0.8 / n
    for ti, ticker in enumerate(tickers):
        p = all_hawkes_params.get(ticker, {})
        etas = []
        for stream_idx in range(4):
            a = p.get('R1_alpha', np.zeros((4, 10, 6)))[stream_idx]
            b = p.get('R1_beta', np.ones((4, 10, 6)))[stream_idx]
            with np.errstate(divide='ignore', invalid='ignore'):
                eta = np.nanmean(np.where(b > 0, a / b, 0.0))
            etas.append(float(eta))
        color = TICKER_COLORS[TICKERS.index(ticker)] if ticker in TICKERS else COLORS['neutral']
        ax_br.bar(x + ti * w - 0.4 + w / 2, etas, w, label=ticker, color=color, alpha=0.85, edgecolor='white')
    ax_br.axhline(1.0, color='red', lw=1, ls='--', alpha=0.7, label='η=1 (critical)')
    ax_br.set_xticks(x)
    ax_br.set_xticklabels(stream_names, rotation=10, fontsize=8)
    ax_br.set_ylabel('Branching ratio $\\eta = \\alpha/\\beta$ (R1)')
    ax_br.set_title('A. Hawkes Branching Ratios (subcritical ↔ η<1)', fontsize=9)
    ax_br.legend(fontsize=7, ncol=2)
    ax_gap = fig.add_subplot(gs[0, 1])
    ticker_list = tickers
    gc_R1 = [all_hawkes_results.get(t, {}).get('gap_closure_R1', np.nan) for t in ticker_list]
    gc_R2 = [all_hawkes_results.get(t, {}).get('gap_closure_R2', np.nan) for t in ticker_list]
    xi = np.arange(len(ticker_list))
    ax_gap.bar(xi - 0.2, gc_R1, 0.35, color=COLORS['R1'], alpha=0.85, label='R1', edgecolor='white')
    ax_gap.bar(xi + 0.2, gc_R2, 0.35, color=COLORS['R2'], alpha=0.85, label='R2', edgecolor='white')
    ax_gap.axhline(0, color='black', lw=0.8, ls='-', alpha=0.3)
    ax_gap.axhline(10, color=COLORS['hawkes'], lw=1, ls='--', alpha=0.6, label='10% threshold')
    ax_gap.set_xticks(xi)
    ax_gap.set_xticklabels(ticker_list)
    ax_gap.set_ylabel('Gap Closure (%)')
    ax_gap.set_title('B. Hawkes Gap Closure $\\frac{MAE_{KBE} - MAE_{Hawkes}}{MAE_{KBE}} \\times 100$', fontsize=9)
    ax_gap.legend(fontsize=8)
    ax_sc = fig.add_subplot(gs[1, 0])
    for ticker in tickers:
        res = all_hawkes_results.get(ticker, {})
        for regime in [1, 2]:
            rk = f'R{regime}'
            kbe_mae = res.get(f'kbe_mae_{rk}', np.nan)
            hk_mae = res.get(f'hawkes_mae_{rk}', np.nan)
            if np.isfinite(kbe_mae) and np.isfinite(hk_mae):
                c = TICKER_COLORS[TICKERS.index(ticker)] if ticker in TICKERS else 'grey'
                marker = 'o' if regime == 1 else 's'
                ax_sc.scatter(kbe_mae, hk_mae, color=c, marker=marker, s=60, alpha=0.85, label=f'{ticker} R{regime}' if False else None)
    lo = 0
    hi = 0.5
    ax_sc.plot([lo, hi], [lo, hi], 'k--', lw=1, alpha=0.5, label='y=x (no improvement)')
    ax_sc.set_xlim(lo, hi)
    ax_sc.set_ylim(lo, hi)
    ax_sc.set_xlabel('KBE MAE vs Empirical')
    ax_sc.set_ylabel('Hawkes MC MAE vs Empirical')
    ax_sc.set_title('C. Hawkes vs KBE Accuracy\n(below diagonal = Hawkes better)', fontsize=9)
    ax_sc.legend(['y=x'], fontsize=7)
    for ticker in tickers:
        res = all_hawkes_results.get(ticker, {})
        for regime in [1, 2]:
            rk = f'R{regime}'
            kbe_mae = res.get(f'kbe_mae_{rk}', np.nan)
            hk_mae = res.get(f'hawkes_mae_{rk}', np.nan)
            if np.isfinite(kbe_mae) and np.isfinite(hk_mae):
                ax_sc.annotate(f'{ticker[0]}R{regime}', (kbe_mae, hk_mae), fontsize=5.5, ha='center')
    ax_rd = fig.add_subplot(gs[1, 1])
    delta_gc = [all_hawkes_results.get(t, {}).get('gap_closure_R2', np.nan) - all_hawkes_results.get(t, {}).get('gap_closure_R1', np.nan) for t in ticker_list]
    colors_d = [COLORS['R2'] if v > 0 else COLORS['R1'] for v in delta_gc]
    ax_rd.bar(xi, delta_gc, color=colors_d, alpha=0.85, edgecolor='white')
    ax_rd.axhline(0, color='black', lw=0.8, ls='-')
    ax_rd.set_xticks(xi)
    ax_rd.set_xticklabels(ticker_list)
    ax_rd.set_ylabel('Gap Closure R2 − R1 (%)')
    ax_rd.set_title('D. Hawkes Effect Stronger in Which Regime?', fontsize=9)
    ax_rd.text(0.02, 0.96, 'Positive → more self-excitation in wide-spread regime', transform=ax_rd.transAxes, fontsize=7, va='top', color='grey')
    path = os.path.join(output_dir, 'fig7_hawkes.pdf')
    _savefig(fig, path, verbose)
    return path

def fig8_three_way_validation(all_tables, all_val_dfs, output_dir, verbose=True):
    _apply_style()
    tickers = [t for t in TICKERS if t in all_val_dfs]
    fig, axes = plt.subplots(len(tickers), 2, figsize=(10, 2.8 * len(tickers)))
    if len(tickers) == 1:
        axes = axes[None, :]
    fig.suptitle('Three-Way Validation: KBE vs Monte Carlo vs Empirical $P(\\text{ask}\\uparrow)$', fontsize=11, fontweight='bold')
    for row, ticker in enumerate(tickers):
        df = all_val_dfs[ticker]
        for col, regime in enumerate([1, 2]):
            ax = axes[row, col]
            sub = df[df['regime'] == regime].dropna(subset=['Empirical'])
            if len(sub) < 3:
                ax.text(0.5, 0.5, 'Insufficient\nEmpirical Data', ha='center', va='center', transform=ax.transAxes, fontsize=9)
                ax.set_visible(True)
                continue
            kbe = sub['KBE'].values
            mc = sub['MC'].values
            emp = sub['Empirical'].values
            ax.scatter(emp, kbe, s=30, alpha=0.75, color=COLORS['R1'], label='KBE', marker='o', zorder=3)
            ax.scatter(emp, mc, s=30, alpha=0.75, color=COLORS['hawkes'], label='MC', marker='s', zorder=3)
            lo = min(emp.min(), kbe.min(), mc.min()) - 0.02
            hi = max(emp.max(), kbe.max(), mc.max()) + 0.02
            ax.plot([lo, hi], [lo, hi], 'k--', lw=0.8, alpha=0.5, label='y=x')
            ax.set_xlim(lo, hi)
            ax.set_ylim(lo, hi)
            mae_kbe = sub['KBE_Emp_err'].mean()
            mae_mc = sub['MC_Emp_err'].mean()
            ax.text(0.04, 0.95, f'KBE MAE={mae_kbe:.3f}\nMC  MAE={mae_mc:.3f}', transform=ax.transAxes, fontsize=7, va='top', bbox=dict(boxstyle='round,pad=0.3', fc='white', alpha=0.7))
            ax.set_xlabel('Empirical $P(\\text{ask}\\uparrow)$', fontsize=8)
            ax.set_ylabel('Model $P(\\text{ask}\\uparrow)$', fontsize=8)
            r_label = '1 tick' if regime == 1 else '≥2 ticks'
            ax.set_title(f'{ticker} — R{regime} (spread={r_label})', fontsize=9)
            if row == 0 and col == 0:
                ax.legend(fontsize=7, loc='lower right')
    plt.tight_layout()
    path = os.path.join(output_dir, 'fig8_three_way_validation.pdf')
    _savefig(fig, path, verbose)
    return path

def generate_all_figures(all_lob: dict, all_params: dict, all_tables: dict, all_boot: dict, all_econ: dict, all_val_dfs: dict, all_hawkes_params: dict, all_hawkes_results: dict, output_dir: str, verbose: bool=True) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    paths = {}
    print(f"\n{'=' * 60}")
    print(f'GENERATING FIGURES → {output_dir}')
    print(f"{'=' * 60}")
    paths['fig1'] = fig1_spread_distribution(all_lob, output_dir, verbose)
    paths['fig2'] = fig2_kbe_surfaces(all_tables, output_dir, verbose)
    if all_boot:
        paths['fig3'] = fig3_delta_P_bootstrap(all_tables, all_boot, output_dir, verbose)
    if all_econ:
        paths['fig4'] = fig4_directional_accuracy(all_econ, output_dir, verbose)
        paths['fig5'] = fig5_log_score(all_econ, output_dir, verbose)
    paths['fig6'] = fig6_rate_matrices(all_params, output_dir, verbose)
    if all_hawkes_results:
        paths['fig7'] = fig7_hawkes(all_hawkes_params, all_hawkes_results, output_dir, verbose)
    if all_val_dfs:
        paths['fig8'] = fig8_three_way_validation(all_tables, all_val_dfs, output_dir, verbose)
    print(f'\n  All figures saved to {output_dir}')
    return paths