

import sys
import io
import time
import numpy as np
import pandas as pd

# Silence the interactive loop in the CFSA module at import
sys.stdin = io.StringIO("q\n")
import SurvCF_CMAPSS_GitHub as cfsa
sys.stdin = sys.__stdin__
print()



UNIT_COL = "unit_number"
TIME_COL = "time_in_cycles"


CF_KWARGS = dict(steps=500, lambda_dist=0.05, lambda_plaus=0.3)
EPSILONS = (1e-4, 1e-3)


TARGET_PCTS = (0.05, 0.10, 0.20, 0.30, 0.50)
OUT_CSV_TEMPLATE = "June5_cfsa_cmapss_summary_target{pct:02d}.csv"
SWEEP_SUMMARY_CSV = "June5_cfsa_cmapss_sweep_summary.csv"


REFINE_TARGET_MARGIN = 1.05



def compute_range_norm(delta_edit, editable_features, df):
    # Compute per-editable-feature range from df (test frame available in cfsa)
    spans = df[editable_features].max(axis=0) - df[editable_features].min(axis=0)
    spans = spans.replace(0, np.nan).to_numpy(dtype=np.float64)
    with np.errstate(divide='ignore', invalid='ignore'):
        normed = np.abs(delta_edit) / spans
    return float(np.nanmean(normed))


def run_on_unit(uid, target_rul_pct):
   
    unit_df = cfsa.test_df[cfsa.test_df[UNIT_COL] == uid]
    last_win = unit_df.tail(cfsa.window)
    if len(last_win) < cfsa.window:
        return None

    decision_time = unit_df[TIME_COL].iloc[-1]
    t0 = time.time()

    result = cfsa.generate_counterfactual_v3(
        model=cfsa.model, unit_id=uid, window_df=last_win,
        feature_cols=cfsa.feature_cols, dt=cfsa.dt,
        editable_features=cfsa.editable_features,
        lower_bounds=cfsa.lower_bounds, upper_bounds=cfsa.upper_bounds,
        decision_time=decision_time,
        train_mean_t=cfsa.train_mean_t, train_cov_inv_t=cfsa.train_cov_inv_t,
        target_rul_improvement_pct=target_rul_pct,
        verbose=False, **CF_KWARGS)

    gs = cfsa.growing_spheres_feature_selection(
        model=cfsa.model, cf_input=result['optimized_input'],
        orig_input=result['original_input'], feature_cols=cfsa.feature_cols,
        editable_features=cfsa.editable_features, dt=cfsa.dt,
        target_rul=result['target_rul'], verbose=False)
    result.update({k: gs[k] for k in [
        'optimized_input','delta','rul_counterfactual','survival_counterfactual',
        'hazards_counterfactual','sparse_profile','changed_features','removed_features']})

   
    if result['changed_features']:
        ref = cfsa.refine_proximity_after_sparsification(
            model=cfsa.model, sparse_cf_input=result['optimized_input'],
            orig_input=result['original_input'], feature_cols=cfsa.feature_cols,
            editable_features=cfsa.editable_features, dt=cfsa.dt,
            kept_features=result['changed_features'],
            lower_bounds=cfsa.lower_bounds, upper_bounds=cfsa.upper_bounds,
            target_rul=result['target_rul'] * REFINE_TARGET_MARGIN,
            train_mean_t=cfsa.train_mean_t, train_cov_inv_t=cfsa.train_cov_inv_t,
            lambda_plaus=CF_KWARGS.get('lambda_plaus',0.3), lr=5e-3, steps=300, verbose=False)
        result.update({k: ref[k] for k in [
            'optimized_input','delta','rul_counterfactual','survival_counterfactual',
            'hazards_counterfactual','sparse_profile','changed_features']})

    plaus = cfsa.compute_plausibility_score(
        cf_input=result['optimized_input'], iso_forest=cfsa.iso_forest,
        plaus_matrix=cfsa.plaus_matrix, feature_cols=cfsa.feature_cols,
        editable_features=cfsa.editable_features)
    result.update(plaus)
    runtime = time.time() - t0

    delta = result['delta']
    editable_idx = [cfsa.feature_cols.index(f) for f in cfsa.editable_features]
    delta_edit = delta[:, editable_idx]
    n_editable = max(len(cfsa.editable_features), 1)
    changed = list(result.get('changed_features', []))

    # Proximity: per-cell L2 (norm(delta) / (L*D))
    L, D = delta.shape
    prox_scalar = float(np.linalg.norm(delta))
    prox_per_cell = prox_scalar / (L * D)

    metrics = {
        'unit_id': uid,
        'target_pct': target_rul_pct,
        'n_editable': n_editable,
        'n_changed_features': len(changed),
        'feature_sparsity_l0': float(1.0 - (len(changed) / n_editable)),
        'proximity': prox_per_cell,
        'proximity_scalar': prox_scalar,
        'validity': 1.0 if result['rul_counterfactual'] >= result['target_rul'] else 0.0,
        'plausibility': 1.0 if result.get('is_plausible') else 0.0,
        'plaus_score': result.get('plausibility_score', np.nan),
        'rul_orig': float(result['rul_original']),
        'rul_cf': float(result['rul_counterfactual']),
        'target_rul': float(result['target_rul']),
        'runtime_sec': runtime,
    }

    abs_delta = np.abs(delta_edit)
    for eps in EPSILONS:
        metrics[f'cell_sparsity_eps_{eps:g}'] = float(np.mean(abs_delta < eps))
        feat_changed = int(np.sum(np.max(abs_delta, axis=0) >= eps))
        metrics[f'feature_sparsity_eps_{eps:g}'] = float(1.0 - feat_changed / n_editable)
        metrics[f'changed_features_eps_{eps:g}'] = feat_changed

    return metrics


def _per_target_run(units, target_pct):
    """Run all units at a single target percentage. Returns the per-engine
    DataFrame and a one-row summary dict for the comparison table."""
    rows = []
    for i, uid in enumerate(units, 1):
        print(f"  [{i:3d}/{len(units)}] unit {str(uid):<6} ... ", end='', flush=True)
        try:
            row = run_on_unit(uid, target_pct)
        except Exception as e:
            print(f"FAILED ({type(e).__name__}: {e})")
            continue
        if row is None:
            print("SKIPPED (insufficient cycles)")
            continue
        rows.append(row)
        print(f"RUL {row['rul_orig']:6.2f} -> {row['rul_cf']:6.2f}  "
              f"V={int(row['validity'])} P={int(row['plausibility'])}  "
              f"changed {row['n_changed_features']}/{row['n_editable']}  "
              f"L0={row['feature_sparsity_l0']:.2f}  t={row['runtime_sec']:4.1f}s")

    df = pd.DataFrame(rows)
    if df.empty:
        return df, None

    out_csv = OUT_CSV_TEMPLATE.format(pct=int(round(target_pct * 100)))
    df.to_csv(out_csv, index=False)

    summary = {
        'target_pct': target_pct,
        'n_engines':  len(df),
        'validity':            f"{df['validity'].mean():.3f} ± {df['validity'].std():.3f}",
        'proximity':           f"{df['proximity'].mean():.3f} ± {df['proximity'].std():.3f}",
        'feature_sparsity_l0': f"{df['feature_sparsity_l0'].mean():.3f} ± {df['feature_sparsity_l0'].std():.3f}",
        'plausibility':        f"{df['plausibility'].mean():.3f} ± {df['plausibility'].std():.3f}",
        'runtime_sec':         f"{df['runtime_sec'].mean():.3f} ± {df['runtime_sec'].std():.3f}",
        'rul_imp_mean_pct':    float(100.0 * (df['rul_cf'] - df['rul_orig']).mean()
                                     / max(df['rul_orig'].mean(), 1e-9)),
        'csv': out_csv,
    }
    return df, summary


def main():
    units = cfsa.available_units
    print('\nCFSA evaluation — target-RUL-improvement sweep on C-MAPSS')
    print(f'EDITABLE = {cfsa.editable_features} | Units = {len(units)}')
    print(f'CF settings (excluding target) = {CF_KWARGS}')
    print(f'Targets to sweep = {[f"{p*100:.0f}%" for p in TARGET_PCTS]}\n')

    sweep_summaries = []
    for target_pct in TARGET_PCTS:
        print('\n' + '#' * 80)
        print(f'#  Target RUL improvement = {target_pct * 100:.0f} %')
        print('#' * 80)
        _, summary = _per_target_run(units, target_pct)
        if summary is not None:
            sweep_summaries.append(summary)

    if not sweep_summaries:
        print('\n  No engines evaluated across any target.')
        return

    # ---- Comparative table across all targets ----
    sweep_df = pd.DataFrame(sweep_summaries)
    sweep_df.to_csv(SWEEP_SUMMARY_CSV, index=False)

    print('\n' + '=' * 100)
    print(f"  C-MAPSS validity-vs-target sweep — {len(sweep_summaries)} targets, "
          f"EDITABLE = {cfsa.editable_features}")
    print('=' * 100)
    header = f"  {'Target':>7}  {'Engines':>7}  {'Validity ↑':>15}  {'Proximity ↓':>15}  " \
             f"{'Sparsity L0 ↑':>15}  {'Plaus. ↑':>15}  {'Runtime (s) ↓':>15}"
    print(header)
    print('  ' + '-' * (len(header) - 2))
    for s in sweep_summaries:
        print(f"  {s['target_pct']*100:5.0f}%   {s['n_engines']:>7}  "
              f"{s['validity']:>15}  {s['proximity']:>15}  "
              f"{s['feature_sparsity_l0']:>15}  {s['plausibility']:>15}  "
              f"{s['runtime_sec']:>15}")
    print('=' * 100)
    print(f"\n  Per-target CSVs   -> {OUT_CSV_TEMPLATE.format(pct=int(round(TARGET_PCTS[0]*100)))} ... "
          f"{OUT_CSV_TEMPLATE.format(pct=int(round(TARGET_PCTS[-1]*100)))}")
    print(f"  Sweep summary CSV -> {SWEEP_SUMMARY_CSV}\n")


if __name__ == '__main__':
    main()
