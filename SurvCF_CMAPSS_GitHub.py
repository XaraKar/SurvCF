import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import seaborn as sns
from torch.nn.utils.rnn import pad_sequence
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import IsolationForest
import random

seed = 1234
random.seed(seed)
np.random.seed(seed)
torch.manual_seed(seed)


df = pd.read_csv("Address/to/the/data.csv", index_col=0)


def scale_feature_frames(train_df, val_df, test_df,
                         unit_col="unit_number", time_col="time_in_cycles"):
    feat_cols = feature_cols_from(train_df, unit_col, time_col)
    scaler = StandardScaler()
    train_df[feat_cols] = scaler.fit_transform(train_df[feat_cols].values)
    val_df[feat_cols]   = scaler.transform(val_df[feat_cols].values)
    test_df[feat_cols]  = scaler.transform(test_df[feat_cols].values)
    return feat_cols, scaler


def Prepare2Survival(df, unit_col="unit_number", time_col="time_in_cycles",
                     eos=None, observed_col="observed_time", event_col="event"):
    df = df.copy()
    fail_time = df.groupby(unit_col)[time_col].max()
    df["__fail_time__"] = df[unit_col].map(fail_time)
    ev_map = df.groupby(unit_col)["label"].max().to_dict()
    df[event_col] = df[unit_col].map(ev_map).astype(int)
    if eos is None:
        eos = df[time_col].max()
    is_failed = df[event_col].values == 1
    t  = df[time_col].values
    tf = df["__fail_time__"].values
    obs_time = np.where(is_failed, tf - t, eos - t)
    df[observed_col] = np.maximum(obs_time, 0.0)
    return df


def feature_cols_from(df, unit_col, time_col):
    exclude = {unit_col, time_col, "event", "observed_time", "__fail_time__", "label"}
    return [c for c in df.columns if c not in exclude]


def clamp_to_tau(df, unit_col="unit_number", time_col="time_in_cycles", eos=None):
    out = []
    for u, g in df.groupby(unit_col, sort=False):
        g = g.sort_values(time_col).copy()
        tf  = g[time_col].max()
        tau = tf if eos is None else min(tf, eos)
        out.append(g[g[time_col] <= tau])
    return pd.concat(out, ignore_index=True)


def split(df, unit_col="unit_number", train_percentage=0.7,
          val_percentage=0.15, random_state=1234):
    rng_units = pd.Series(df[unit_col].unique()).sample(frac=1, random_state=random_state).values
    n    = len(rng_units)
    n_tr = int(train_percentage * n)
    n_va = int(val_percentage * n)
    train_df = df[df[unit_col].isin(rng_units[:n_tr])].copy()
    val_df   = df[df[unit_col].isin(rng_units[n_tr:n_tr+n_va])].copy()
    test_df  = df[df[unit_col].isin(rng_units[n_tr+n_va:])].copy()
    return train_df, val_df, test_df


class SurvDatasetStrict(Dataset):
    def __init__(self, df, unit_col="unit_number", time_col="time_in_cycles",
                 feature_cols=None, window=30, dt=5, drop_last=False):
        self.unit_col     = unit_col
        self.time_col     = time_col
        self.window       = int(window)
        self.dt           = float(dt)
        self.drop_last    = drop_last
        self.feature_cols = feature_cols or feature_cols_from(df, unit_col, time_col)
        self.groups       = {}
        self.samples      = []

        for u, g in df.groupby(unit_col, sort=False):
            g = g.sort_values(time_col).reset_index(drop=True)
            self.groups[u] = g
            n          = len(g)
            unit_event = int(g["event"].iloc[-1])
            end = n; k = 0
            while end > 0:
                start = max(0, end - self.window)
                L     = end - start
                if L < self.window and self.drop_last:
                    break
                if g.loc[end - 1, "observed_time"] < 0:
                    end = start; k += 1; continue
                self.samples.append((u, start, L, k, unit_event))
                end = start; k += 1

        max_obs    = max(k * L for (_, _, L, k, _) in self.samples)
        self.T_max = int(np.floor(max_obs / self.dt))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        u, s, L, k, unit_event = self.samples[idx]
        g  = self.groups[u]
        X  = torch.tensor(g.loc[s:s+L-1, self.feature_cols].values, dtype=torch.float32)
        t_idx     = int(np.clip(np.floor(k * L / self.dt), 0, self.T_max - 1))
        event_win = 1 if (unit_event == 1 and k == 0) else 0
        return (X, torch.tensor(L), torch.tensor(t_idx), torch.tensor(event_win))


def collate_pad(batch):
    seqs, lengths, t_idx, event = zip(*batch)
    return pad_sequence(seqs, batch_first=True), torch.stack(lengths), \
           torch.stack(t_idx), torch.stack(event)


class SurvivalLSTM(nn.Module):
    def __init__(self, input_dim, hidden_dim, T_max):
        super().__init__()
        self.rnn = nn.LSTM(input_dim, hidden_dim, batch_first=True)
        self.fc  = nn.Linear(hidden_dim, T_max)

    def forward(self, x, lengths):
        packed = pack_padded_sequence(x, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (h, _) = self.rnn(packed)
        return torch.sigmoid(self.fc(h[-1]))


def survival_nll(hazards, t_idx, events, eps=1e-7):
    hazards  = hazards.clamp(eps, 1 - eps)
    cum_logS = torch.cumsum(torch.log1p(-hazards), dim=1)
    B        = hazards.shape[0]
    idx      = torch.arange(B, device=hazards.device)
    logS_tm1 = torch.where(t_idx > 0, cum_logS[idx, t_idx - 1],
                           torch.zeros_like(hazards[:, 0]))
    loglik = events * (logS_tm1 + torch.log(hazards[idx, t_idx])) + \
             (1 - events) * cum_logS[idx, t_idx]
    return -loglik.mean()


def train_survival_with_kfold(combined_df, feature_cols, window=20, dt=5,
                               n_splits=5, epochs=100, lr=1e-4,
                               device="cpu", verbose=True):

    from sklearn.model_selection import GroupKFold
    gkfold    = GroupKFold(n_splits=n_splits)
    units     = combined_df["unit_number"].values
    input_dim = len(feature_cols)
    fold_results  = []
    best_val_loss = float('inf')   # best across all folds
    best_model    = None

    for fold_idx, (train_idx, val_idx) in enumerate(
            gkfold.split(combined_df, groups=units), 1):
        if verbose:
            print(f"\n{'='*60}\nFold {fold_idx}/{n_splits}\n{'='*60}")
        fold_train = combined_df.iloc[train_idx].copy()
        fold_val   = combined_df.iloc[val_idx].copy()
        ds_tr = SurvDatasetStrict(fold_train, feature_cols=feature_cols, window=window, dt=dt)
        ds_va = SurvDatasetStrict(fold_val,   feature_cols=feature_cols, window=window, dt=dt)
        dl_tr = DataLoader(ds_tr, batch_size=64, shuffle=True,  collate_fn=collate_pad)
        dl_va = DataLoader(ds_va, batch_size=64, shuffle=False, collate_fn=collate_pad)
        T_max = ds_tr.T_max
        fold_model = SurvivalLSTM(input_dim, hidden_dim=32, T_max=T_max).to(device)
        opt = torch.optim.Adam(fold_model.parameters(), lr=lr)

        # --- within-fold best-checkpoint tracking -----------------------
        best_val_within   = float('inf')
        best_state_within = None
        best_epoch_within = -1
        # ---------------------------------------------------------------

        for ep in range(epochs):
            fold_model.train()
            tr_tot = 0.0
            for X, lengths, t_idx, event in dl_tr:
                X=X.to(device); lengths=lengths.to(device)
                t_idx=t_idx.to(device); event=event.to(device)
                loss = survival_nll(fold_model(X, lengths), t_idx, event)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(fold_model.parameters(),
                                                max_norm=1.0)
                opt.step()
                tr_tot += loss.item()
            fold_model.eval()
            va_tot = 0.0
            with torch.no_grad():
                for X, lengths, t_idx, event in dl_va:
                    X=X.to(device); lengths=lengths.to(device)
                    t_idx=t_idx.to(device); event=event.to(device)
                    va_tot += survival_nll(fold_model(X, lengths), t_idx, event).item()
            val_loss = va_tot / max(1, len(dl_va))

            # Snapshot the model whenever val loss improves within this fold
            if val_loss < best_val_within:
                best_val_within   = val_loss
                best_state_within = copy.deepcopy(fold_model.state_dict())
                best_epoch_within = ep + 1

            if verbose and (ep + 1) % 10 == 0:
                print(f"Epoch {ep+1:3d}: train={tr_tot/max(1,len(dl_tr)):.4f}  "
                      f"val={val_loss:.4f}  "
                      f"(best in fold: {best_val_within:.4f} @ ep {best_epoch_within})")

        # Restore best-within-fold checkpoint before cross-fold comparison
        if best_state_within is not None:
            fold_model.load_state_dict(best_state_within)

        if verbose:
            print(f"  Fold {fold_idx} best: val_loss={best_val_within:.4f} "
                  f"at epoch {best_epoch_within}")

        # Cross-fold comparison uses the best-within-fold loss
        if best_val_within < best_val_loss:
            best_val_loss = best_val_within
            best_model    = fold_model

        fold_results.append({
            'fold':          fold_idx,
            'best_val_loss': best_val_within,
            'best_epoch':    best_epoch_within,
        })

    if verbose:
        print(f"\nOverall best val_loss={best_val_loss:.4f}\n")
    return best_model, fold_results, input_dim, T_max


def hazards_to_conditional_survival(hazards, eps=1e-7):
    hazards = hazards.clamp(eps, 1 - eps)
    S_cond  = torch.cat([torch.ones(1, device=hazards.device),
                         torch.cumprod(1.0 - hazards, dim=0)[:-1]])
    return S_cond


def percentile_bounds(train_df, editable_features, q_low=0.01, q_high=0.99):
    return (train_df[editable_features].quantile(q_low).to_dict(),
            train_df[editable_features].quantile(q_high).to_dict())


def widen_if_too_tight(lower_bounds, upper_bounds, min_width=0.25):
    for f in lower_bounds:
        if upper_bounds[f] - lower_bounds[f] < min_width:
            mid = 0.5 * (upper_bounds[f] + lower_bounds[f])
            lower_bounds[f] = mid - min_width / 2
            upper_bounds[f] = mid + min_width / 2
    return lower_bounds, upper_bounds



MODEL_CACHE_FP = "address/to/the/model.pt"


def save_trained_artifacts(model, scaler, lower_bounds, upper_bounds,
                           feature_cols, T_max, input_dim, test_df,
                           hidden_dim=32, path=MODEL_CACHE_FP):
    torch.save({"model_state": model.state_dict(), "T_max": T_max,
                "input_dim": input_dim, "hidden_dim": hidden_dim,
                "scaler": scaler, "lower_bounds": lower_bounds,
                "upper_bounds": upper_bounds, "feature_cols": feature_cols,
                "test_df": test_df}, path)
    print(f"Saved trained-model bundle → {path}")


def load_trained_artifacts(path=MODEL_CACHE_FP):
    bundle = torch.load(path, weights_only=False)
    model  = SurvivalLSTM(bundle["input_dim"], bundle["hidden_dim"], bundle["T_max"])
    model.load_state_dict(bundle["model_state"])
    model.eval()
    return (model, bundle["scaler"], bundle["lower_bounds"], bundle["upper_bounds"],
            bundle["feature_cols"], bundle["T_max"], bundle["input_dim"], bundle["test_df"])


#You can also add physics-based constraints to the loss function.
def generate_counterfactual_v3(
    model, unit_id, window_df, feature_cols, dt,
    editable_features, lower_bounds, upper_bounds, decision_time,
    lr=1e-2, steps=500, lambda_dist=0.05, lambda_smooth=0.02,
    lambda_rul=1.0, target_rul_improvement_pct=0.5,
    lambda_physics_correlation=0.5, lambda_w32_monotonic=0.3,
    lambda_settings_smooth=0.2, enforce_start=True,
    lambda_plaus=0.3, train_mean_t=None, train_cov_inv_t=None,
    step1_overshoot=1.2,
    verbose=True, device="cpu",
):
   
    model.eval()
    orig_np = window_df[feature_cols].values.astype(np.float32)
    X_orig  = torch.tensor(orig_np, dtype=torch.float32, device=device)
    L, D    = X_orig.shape
    length_tensor = torch.tensor([L], device=device)

    with torch.no_grad():
        h0  = model(X_orig.unsqueeze(0), length_tensor)[0]
        S0  = hazards_to_conditional_survival(h0)
        rul_orig = (S0.sum() * dt).item()
    target_rul          = rul_orig * (1.0 + target_rul_improvement_pct)   # nominal — used by GS
    target_rul_internal = target_rul * step1_overshoot                    # Step 1 aims higher

    editable_idx = [feature_cols.index(f) for f in editable_features]
    editable_mask = torch.zeros(D, device=device)
    editable_mask[editable_idx] = 1.0
    time_mask = torch.ones((L, D), device=device)
    if enforce_start:
        time_mask[0, :] = 0.0

    Z  = torch.nn.Parameter(torch.zeros((1, L, D), dtype=torch.float32, device=device))
    lb = torch.tensor([lower_bounds.get(c, -1e9) for c in feature_cols],
                      dtype=torch.float32, device=device)
    ub = torch.tensor([upper_bounds.get(c,  1e9) for c in feature_cols],
                      dtype=torch.float32, device=device)
    opt = torch.optim.Adam([Z], lr=lr)

    
    mahal_orig = torch.tensor(0.0)
    if lambda_plaus > 0 and train_mean_t is not None and train_cov_inv_t is not None:
        with torch.no_grad():
            orig_mean = X_orig[:, editable_idx].mean(dim=0)
            d0 = orig_mean - train_mean_t.to(device)
            mahal_orig = torch.sqrt(d0 @ train_cov_inv_t.to(device) @ d0 + 1e-8)

    has_flow = ("W32" in feature_cols and "Ps30" in feature_cols)
    if has_flow:
        w32_idx  = feature_cols.index("W32")
        ps30_idx = feature_cols.index("Ps30")
    settings_idx = [feature_cols.index(f) for f in editable_features
                    if f in ["setting_1", "setting_2"]]

    def project(Z):
        X_raw = X_orig.unsqueeze(0) + Z
        X_raw[..., editable_mask == 0] = X_orig[:, editable_mask == 0]
        if enforce_start:
            X_raw[:, 0, :] = X_orig[0, :]
        return torch.max(torch.min(X_raw, ub.view(1,1,D)), lb.view(1,1,D))

    for step in range(steps):
        opt.zero_grad()
        X_cf = project(Z)
        hazards = model(X_cf, length_tensor)[0]
        S_cond  = hazards_to_conditional_survival(hazards)
        rul     = S_cond.sum() * dt

        diff    = (X_cf[0] - X_orig) * editable_mask * time_mask
        dist    = torch.norm(diff, p=2)
        smooth  = torch.norm(diff[1:] - diff[:-1], p=2) if L > 1 else rul.new_tensor(0.0)

        physics_corr = rul.new_tensor(0.0)
        if lambda_physics_correlation > 0 and has_flow:
            anticorr     = -torch.sum(diff[:, w32_idx] * diff[:, ps30_idx])
            physics_corr = torch.relu(anticorr)

        w32_mono = rul.new_tensor(0.0)
        if lambda_w32_monotonic > 0 and has_flow and L > 1:
            w32_mono = torch.sum(torch.relu(-diff[1:, w32_idx]))

        settings_smooth = rul.new_tensor(0.0)
        if lambda_settings_smooth > 0:
            for si in settings_idx:
                if L > 1:
                    settings_smooth = settings_smooth + torch.norm(diff[1:, si] - diff[:-1, si], p=2)

        
        mahal = rul.new_tensor(0.0)
        if lambda_plaus > 0 and train_mean_t is not None and train_cov_inv_t is not None:
            cf_mean = X_cf[0, :, editable_idx].mean(dim=0)          # (n_editable,)
            d = cf_mean - train_mean_t.to(device)
            mahal_cf = torch.sqrt(d @ train_cov_inv_t.to(device) @ d + 1e-8)
            mahal = torch.relu(mahal_cf - mahal_orig)                # excess anomaly only

        loss = (lambda_rul   * torch.relu(target_rul_internal - rul) +
                lambda_dist  * dist +
                lambda_smooth * smooth +
                lambda_physics_correlation * physics_corr +
                lambda_w32_monotonic       * w32_mono +
                lambda_settings_smooth     * settings_smooth +
                lambda_plaus               * mahal)
        loss.backward(); opt.step()

        if verbose and (step % 100 == 0 or step == steps - 1):
            pct = max(0, 100 * (rul.item() - rul_orig) / (target_rul_internal - rul_orig + 1e-6))
            print(f"  [Step1 unit {unit_id}] step {step:03d} | "
                  f"RUL={rul.item():.2f} internal_target={target_rul_internal:.2f} ({pct:.1f}%)  "
                  f"mahal={mahal.item():.3f}")

    with torch.no_grad():
        h_orig = model(X_orig.unsqueeze(0), length_tensor)[0]
        S_orig = hazards_to_conditional_survival(h_orig)
        h_cf   = model(project(Z), length_tensor)[0]
        S_cf   = hazards_to_conditional_survival(h_cf)
        rul_orig_final = (S_orig.sum() * dt).item()
        rul_cf_final   = (S_cf.sum()   * dt).item()

    optimized = project(Z).detach().cpu().numpy().squeeze(0)
    return {
        "unit_id": unit_id, "decision_time": decision_time,
        "optimized_input": optimized, "original_input": orig_np,
        "delta": optimized - orig_np,
        "rul_original": rul_orig_final, "rul_counterfactual": rul_cf_final,
        "target_rul": target_rul,
        "rul_improvement_pct_achieved": 100*(rul_cf_final-rul_orig_final)/(rul_orig_final+1e-6),
        "hazards_original": h_orig.cpu().numpy(), "hazards_counterfactual": h_cf.cpu().numpy(),
        "survival_original": S_orig.cpu().numpy(), "survival_counterfactual": S_cf.cpu().numpy(),
    }




def growing_spheres_feature_selection(
    model, cf_input, orig_input, feature_cols,
    editable_features, dt, target_rul,
    device="cpu", verbose=True,
):
   
    current_cf = cf_input.copy()
    L = current_cf.shape[0]
    length_tensor = torch.tensor([L], device=device)

    delta = current_cf - orig_input   # (L, D)

    # Per-feature mean |delta| — sort ascending (least impactful first)
    feat_importance = {
        f: float(np.abs(delta[:, feature_cols.index(f)]).mean())
        for f in editable_features
    }
    sorted_features = sorted(feat_importance, key=feat_importance.get)

    removed = []
    kept    = []

    for f in sorted_features:
        fi        = feature_cols.index(f)
        trial_cf  = current_cf.copy()
        trial_cf[:, fi] = orig_input[:, fi]   # zero out entire feature group

        X_trial = torch.tensor(trial_cf, dtype=torch.float32, device=device).unsqueeze(0)
        with torch.no_grad():
            hazards   = model(X_trial, length_tensor)[0]
            S_trial   = hazards_to_conditional_survival(hazards)
            rul_trial = (S_trial.sum() * dt).item()

        if rul_trial >= target_rul:
            current_cf = trial_cf    # feature not needed — keep it zeroed out
            removed.append(f)
            if verbose:
                print(f"  [GS Step2] Removed '{f}'  (mean|Δ|={feat_importance[f]:.4f})  "
                      f"→ RUL still {rul_trial:.2f} ≥ target {target_rul:.2f}")
        else:
            kept.append(f)
            if verbose:
                print(f"  [GS Step2] Kept    '{f}'  (mean|Δ|={feat_importance[f]:.4f})  "
                      f"→ RUL would drop to {rul_trial:.2f} < target {target_rul:.2f}")

    # Final RUL with sparse CF
    X_final = torch.tensor(current_cf, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        h_final = model(X_final, length_tensor)[0]
        S_final = hazards_to_conditional_survival(h_final)
        rul_final = (S_final.sum() * dt).item()

    final_delta      = current_cf - orig_input
    feat_mean_abs    = np.abs(final_delta).mean(axis=0)
    CHANGE_THRESHOLD = 1e-6
    sparse_profile   = {f: float(feat_mean_abs[feature_cols.index(f)]) for f in editable_features}
    changed_features = [f for f, v in sparse_profile.items() if v > CHANGE_THRESHOLD]

    return {
        "optimized_input":    current_cf,
        "delta":              final_delta,
        "rul_counterfactual": rul_final,
        "survival_counterfactual": S_final.cpu().numpy(),
        "hazards_counterfactual":  h_final.cpu().numpy(),
        "sparse_profile":    sparse_profile,
        "changed_features":  changed_features,   # features GS kept (necessary)
        "removed_features":  removed,             # features GS zeroed out (not needed)
    }




def refine_proximity_after_sparsification(
    model, sparse_cf_input, orig_input, feature_cols, editable_features, dt,
    kept_features, lower_bounds, upper_bounds, target_rul,
    train_mean_t=None, train_cov_inv_t=None,
    lambda_plaus=0.3, lr=5e-3, steps=300,
    device="cpu", verbose=True,
):

    model.eval()
    L, D = orig_input.shape
    length_tensor = torch.tensor([L], device=device)
    orig_t = torch.tensor(orig_input, dtype=torch.float32, device=device)

    kept_idx      = [feature_cols.index(f) for f in kept_features]
    editable_idx  = [feature_cols.index(f) for f in editable_features]
    kept_mask     = torch.zeros(D, device=device)
    kept_mask[kept_idx] = 1.0

    # Start from original — find minimum change, not from overshot CF
    Z  = torch.nn.Parameter(torch.zeros((1, L, D), dtype=torch.float32, device=device))
    lb = torch.tensor([lower_bounds.get(c, -1e9) for c in feature_cols],
                      dtype=torch.float32, device=device)
    ub = torch.tensor([upper_bounds.get(c,  1e9) for c in feature_cols],
                      dtype=torch.float32, device=device)
    opt = torch.optim.Adam([Z], lr=lr)

    # Original's Mahalanobis distance — CF must not exceed this
    mahal_orig = torch.tensor(0.0)
    if lambda_plaus > 0 and train_mean_t is not None and train_cov_inv_t is not None:
        with torch.no_grad():
            d0 = orig_t[:, editable_idx].mean(dim=0) - train_mean_t.to(device)
            mahal_orig = torch.sqrt(d0 @ train_cov_inv_t.to(device) @ d0 + 1e-8)

    def project(Z):
        X_raw = orig_t.unsqueeze(0) + Z * kept_mask.view(1, 1, D)
        return torch.max(torch.min(X_raw, ub.view(1, 1, D)), lb.view(1, 1, D))

    for step in range(steps):
        opt.zero_grad()
        X_cf    = project(Z)
        hazards = model(X_cf, length_tensor)[0]
        S_cond  = hazards_to_conditional_survival(hazards)
        rul     = S_cond.sum() * dt

        diff  = (X_cf[0] - orig_t) * kept_mask
        dist  = torch.norm(diff, p=2)
        smooth = torch.norm(diff[1:] - diff[:-1], p=2) if L > 1 else rul.new_tensor(0.0)

        mahal = rul.new_tensor(0.0)
        if lambda_plaus > 0 and train_mean_t is not None and train_cov_inv_t is not None:
            d = X_cf[0, :, editable_idx].mean(dim=0) - train_mean_t.to(device)
            mahal_cf = torch.sqrt(d @ train_cov_inv_t.to(device) @ d + 1e-8)
            mahal = torch.relu(mahal_cf - mahal_orig)

        loss = (2.0  * torch.relu(target_rul - rul) +   # RUL target — dominant term
                0.05 * dist +                             # proximity — secondary
                0.02 * smooth +
                lambda_plaus * mahal)
        loss.backward(); opt.step()

        if verbose and (step % 100 == 0 or step == steps - 1):
            print(f"  [Refine] step {step:03d} | RUL={rul.item():.2f} target={target_rul:.2f} "
                  f"dist={dist.item():.4f}  mahal={mahal.item():.3f}")

    refined = project(Z).detach().cpu().numpy().squeeze(0)
    # Safety: ensure removed features are exactly at orig
    for f in editable_features:
        if f not in kept_features:
            fi = feature_cols.index(f)
            refined[:, fi] = orig_input[:, fi]

    # Recompute RUL / survival for refined CF
    X_ref = torch.tensor(refined, dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        h_ref = model(X_ref, length_tensor)[0]
        S_ref = hazards_to_conditional_survival(h_ref)
        rul_refined = (S_ref.sum() * dt).item()

    final_delta   = refined - orig_input
    feat_mean_abs = np.abs(final_delta).mean(axis=0)
    CHANGE_THRESHOLD = 1e-6
    sparse_profile   = {f: float(feat_mean_abs[feature_cols.index(f)]) for f in editable_features}
    changed_features = [f for f, v in sparse_profile.items() if v > CHANGE_THRESHOLD]

    return {
        "optimized_input":         refined,
        "delta":                   final_delta,
        "rul_counterfactual":      rul_refined,
        "survival_counterfactual": S_ref.cpu().numpy(),
        "hazards_counterfactual":  h_ref.cpu().numpy(),
        "sparse_profile":          sparse_profile,
        "changed_features":        changed_features,
    }



def extract_plausibility_matrix(train_df, feature_cols, editable_features,
                                 window, unit_col="unit_number",
                                 time_col="time_in_cycles"):
    
    editable_idx = [feature_cols.index(f) for f in editable_features]
    rows = []
    for _, g in train_df.groupby(unit_col):
        g = g.sort_values(time_col).reset_index(drop=True)
        vals = g[feature_cols].values.astype(np.float32)
        n = len(vals)
        for start in range(0, n - window + 1, window):
            w = vals[start:start + window, :]
            rows.append(w[:, editable_idx].mean(axis=0))
    return np.array(rows, dtype=np.float32)


def compute_plausibility_score(cf_input, iso_forest, plaus_matrix,
                                feature_cols, editable_features):
   
    editable_idx = [feature_cols.index(f) for f in editable_features]
    cf_mean = cf_input[:, editable_idx].mean(axis=0).reshape(1, -1)
    score = float(iso_forest.decision_function(cf_mean)[0])
    train_scores = iso_forest.decision_function(plaus_matrix)
    percentile = float(np.mean(train_scores <= score) * 100)
    return {
        "plausibility_score":      score,
        "is_plausible":            score > 0,
        "plausibility_percentile": percentile,
    }



CMAPSS_PLOT_DIR = "address/to/save/plots"


def _save_plot(fig, unit_id, tag):
    import os
    from datetime import datetime
    os.makedirs(CMAPSS_PLOT_DIR, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = os.path.join(CMAPSS_PLOT_DIR, f"cmapss_unit{unit_id}_{tag}_{stamp}.png")
    fig.savefig(path, dpi=150, bbox_inches='tight')
    print(f"Plot saved: {path}")


def plot_plausibility_report(plaus_result, plaus_matrix, iso_forest, unit_id=None):
   
    train_scores = iso_forest.decision_function(plaus_matrix)
    cf_score     = plaus_result["plausibility_score"]
    is_plaus     = plaus_result["is_plausible"]
    pct          = plaus_result["plausibility_percentile"]

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(train_scores, bins=30, color="steelblue", alpha=0.7,
            edgecolor="white", label="Training windows")
    ax.axvline(0, color="gray", linestyle="--", linewidth=1.5,
               label="Decision boundary (0)")
    cf_color = "#2ca02c" if is_plaus else "#d62728"
    ax.axvline(cf_score, color=cf_color, linestyle="-", linewidth=2.5,
               label=f"CF score = {cf_score:.3f}")
    ax.set_xlabel("IsolationForest score  (higher = more plausible)")
    ax.set_ylabel("Count")
    status = "PLAUSIBLE" if is_plaus else "IMPLAUSIBLE"
    title  = (f"Plausibility — CF is {status}  "
              f"(score={cf_score:.3f}, {pct:.1f}th percentile of training)")
    if unit_id is not None:
        title = f"Unit {unit_id}  —  " + title
    ax.set_title(title, fontsize=10, fontweight="bold", color=cf_color)
    ax.legend(fontsize=9)
    plt.tight_layout()
    if unit_id is not None:
        _save_plot(fig, unit_id, "plausibility")
    plt.show()


def plot_sparse_delta_summary(result, unit_id=None):
    
    profile = result["sparse_profile"]
    changed = set(result["changed_features"])

    features = list(profile.keys())
    values   = [profile[f] for f in features]
    colors   = ["#2ca02c" if f in changed else "#d3d3d3" for f in features]

    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(features, values, color=colors, edgecolor="black", linewidth=0.7)
    ax.set_ylabel("Mean |Δ| per feature (scaled units)")
    ax.set_xlabel("Editable feature")
    title = "Growing Spheres sparsity — features kept vs zeroed out"
    if unit_id is not None:
        title = f"Unit {unit_id}  —  " + title
    ax.set_title(title, fontsize=11, fontweight="bold")
    ax.axhline(1e-6, color="red", linestyle="--", linewidth=1, alpha=0.6,
               label="Change threshold")
    ax.legend(fontsize=9)

    for bar, val, f in zip(bars, values, features):
        label = "KEPT" if f in changed else "removed"
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + max(values) * 0.02,
                label, ha="center", va="bottom", fontsize=8,
                color="#2ca02c" if f in changed else "gray")

    plaus = result.get("plausibility_score")
    is_p  = result.get("is_plausible")
    if plaus is not None:
        p_label = f"Plausibility: {'✓' if is_p else '✗'} {plaus:.3f}"
        p_color = "#2ca02c" if is_p else "#d62728"
        ax.text(0.98, 0.95, p_label, transform=ax.transAxes,
                ha="right", va="top", fontsize=9, color=p_color, fontweight="bold")

    ax.text(0.98, 0.82,
            f"{len(changed)}/{len(features)} features changed",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=10, color="#2ca02c" if changed else "gray", fontweight="bold")
    plt.tight_layout()
    if unit_id is not None:
        _save_plot(fig, unit_id, "gs_sparse_profile")
    plt.show()


def plot_all_editable_features(
    original_input, counterfactual_input, editable_features, all_feature_cols,
    window_df=None, time_col="time_in_cycles", unit_id=None, changed_features=None,
    scaler=None,
):
    # Inverse-transform to real physical units for display if scaler is provided
    if scaler is not None:
        orig_plot = scaler.inverse_transform(original_input)
        cf_plot   = scaler.inverse_transform(counterfactual_input)
        units_label = "Real units"
    else:
        orig_plot = original_input
        cf_plot   = counterfactual_input
        units_label = "Scaled units"

    delta = cf_plot - orig_plot   # delta in real units

    n_features = len(editable_features)
    n_cols = 3
    n_rows = int(np.ceil(n_features / n_cols))
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(15, 4 * n_rows))
    axes = axes.flatten()

    time_axis = window_df[time_col].values if window_df is not None \
                else np.arange(original_input.shape[0])

    all_deltas = [delta[:, all_feature_cols.index(f)].flatten() for f in editable_features]
    delta_min  = np.min(np.concatenate(all_deltas))
    delta_max  = np.max(np.concatenate(all_deltas))
    dr         = delta_max - delta_min
    delta_ylim = [delta_min - 0.1*dr, delta_max + 0.1*dr]

    for idx, feature_name in enumerate(editable_features):
        ax = axes[idx]
        fi = all_feature_cols.index(feature_name)
        is_changed = (changed_features is None) or (feature_name in changed_features)
        if not is_changed:
            ax.set_facecolor("#f5f5f5")

        ax.plot(time_axis, orig_plot[:, fi], 'o-', color='blue',
                linewidth=2.5, markersize=5, label='Original', alpha=0.8)
        ax.plot(time_axis, cf_plot[:, fi], 's--', color='orange',
                linewidth=2.5, markersize=5, label='Counterfactual', alpha=0.8)
        ax.set_xlabel('Time (cycles)', fontsize=10)
        ax.set_ylabel(units_label, fontsize=10)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='upper left', fontsize=9)

        ax2 = ax.twinx()
        bar_color = '#2ca02c' if is_changed else '#d3d3d3'
        ax2.bar(time_axis, delta[:, fi], alpha=0.3, color=bar_color, width=0.6)
        ax2.set_ylabel(f'Δ CF−Orig ({units_label})', fontsize=9,
                       color='#2ca02c' if is_changed else 'gray')
        ax2.tick_params(axis='y', labelcolor='#2ca02c' if is_changed else 'gray')
        ax2.set_ylim(delta_ylim)

        status = "KEPT" if is_changed else "removed by GS"
        ax.set_title(f'{feature_name} | Max|Δ|={np.abs(delta[:, fi]).max():.4f}  [{status}]',
                     fontsize=10, fontweight='bold',
                     color='black' if is_changed else 'gray')

    for idx in range(n_features, len(axes)):
        axes[idx].set_visible(False)

    title = 'Editable Features — after Growing Spheres sparsification (real units)'
    if unit_id is not None:
        title = f"Unit {unit_id} — " + title
    fig.suptitle(title, fontsize=13, fontweight='bold', y=1.00)
    plt.tight_layout()
    if unit_id is not None:
        _save_plot(fig, unit_id, "gs_editable_features")
    plt.show()


def plot_input_heatmap(original, counterfactual, feature_names, unit_id=None, scaler=None):
    if scaler is not None:
        original      = scaler.inverse_transform(original)
        counterfactual = scaler.inverse_transform(counterfactual)
        units_note = " (real units)"
    else:
        units_note = " (scaled)"
    delta = counterfactual - original
    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    for ax, data, cmap, title in zip(
        axes,
        [original, counterfactual, delta],
        ["Blues", "Greens", "coolwarm"],
        [f"Original Input Window{units_note}",
         f"Counterfactual (sparse){units_note}",
         f"Delta (CF − Original){units_note}"]
    ):
        kwargs = {"center": 0} if cmap == "coolwarm" else {}
        sns.heatmap(data, cmap=cmap, ax=ax, **kwargs)
        ax.set_title(title); ax.set_xlabel("Features"); ax.set_ylabel("Time Step")
        ax.set_xticks(np.arange(len(feature_names)) + 0.5)
        ax.set_xticklabels(feature_names, rotation=90)
    if unit_id is not None:
        fig.suptitle(f"Input Heatmap — Unit {unit_id}", fontsize=14,
                     fontweight='bold', y=1.02)
    plt.tight_layout()
    if unit_id is not None:
        _save_plot(fig, unit_id, "gs_heatmap")
    plt.show()


def plot_feature_and_survival_full_series(
    unit_df, window_df, result, feature_name, feature_cols, decision_time,
    time_col="time_in_cycles", dt=1.0, scaler=None,
):
    fi         = feature_cols.index(feature_name)
    full_time  = unit_df[time_col].values
    if scaler is not None:
        full_vals = scaler.inverse_transform(unit_df[feature_cols].values)[:, fi]
        cf_vals   = scaler.inverse_transform(result["optimized_input"])[:, fi]
        y_label   = f"{feature_name} (real units)"
    else:
        full_vals = unit_df[feature_cols].values[:, fi]
        cf_vals   = result["optimized_input"][:, fi]
        y_label   = f"{feature_name} (scaled)"
    ws         = window_df[time_col].iloc[0]
    we         = window_df[time_col].iloc[-1]
    wmask      = (full_time >= ws) & (full_time <= we)
    S_orig     = result["survival_original"]
    S_cf       = result["survival_counterfactual"]
    future     = decision_time + np.arange(len(S_orig)) * dt

    fig, axs = plt.subplots(2, 1, figsize=(12, 7), sharex=False)
    axs[0].plot(full_time, full_vals, color="blue", linewidth=2, label="Original")
    axs[0].axvspan(ws, we, color="gray", alpha=0.25, label="Editable window")
    axs[0].plot(full_time[wmask], cf_vals, color="orange", linestyle="--",
                linewidth=2.5, label="Counterfactual (window)")
    axs[0].set_title(f"Full time series — {feature_name}")
    axs[0].set_ylabel(y_label); axs[0].legend(); axs[0].grid(True)

    axs[1].plot(future, S_orig, color="blue",   linewidth=3, label="Original survival")
    axs[1].plot(future, S_cf,   color="orange", linestyle="--", linewidth=3,
                label="Counterfactual survival")
    axs[1].axhline(0.5, color="gray", linestyle=":", label="50% survival")
    axs[1].set_title("Conditional survival from decision time")
    axs[1].set_xlabel(f"Future time (dt={dt})"); axs[1].set_ylabel("Survival probability")
    axs[1].legend(); axs[1].grid(True)

    uid = result.get('unit_id')
    parts = []
    if uid is not None:
        parts.append(f"Unit {uid}")
    parts.append(f"RUL: {result['rul_original']:.2f} → {result['rul_counterfactual']:.2f}")
    if "changed_features" in result:
        parts.append(f"Changed: {result['changed_features']}")
    if "plausibility_score" in result:
        status = "plausible" if result["is_plausible"] else "implausible"
        parts.append(f"Plausibility: {status} ({result['plausibility_score']:.3f})")
    fig.suptitle("  —  ".join(parts), y=0.98, fontsize=10)
    plt.tight_layout()
    if uid is not None:
        _save_plot(fig, uid, f"gs_{feature_name}_series")
    plt.show()



window = 20
dt     = 5
editable_features = ["add the editable features"]

import os
if os.path.exists(MODEL_CACHE_FP):
    print(f"Loading cached model from {MODEL_CACHE_FP}")
    (model, scaler, lower_bounds, upper_bounds,
     feature_cols, T_max, input_dim, test_df) = load_trained_artifacts()
    print(f"Loaded: T_max={T_max}, input_dim={input_dim}, "
          f"{test_df['unit_number'].nunique()} test units.")
else:
    df["label"] = 1
    eos = 250
    df  = Prepare2Survival(df, eos=eos)
    df  = clamp_to_tau(df, eos=eos)
    train_df, val_df, test_df = split(df, random_state=1234)
    feature_cols, scaler = scale_feature_frames(train_df, val_df, test_df)
    lower_bounds, upper_bounds = percentile_bounds(train_df, editable_features)
    lower_bounds, upper_bounds = widen_if_too_tight(lower_bounds, upper_bounds)
    model, _, input_dim, T_max = train_survival_with_kfold(
        train_df, feature_cols, window=window, dt=dt,
        n_splits=5, epochs=100, lr=1e-4, device="cpu", verbose=True)
    save_trained_artifacts(model, scaler, lower_bounds, upper_bounds,
                           feature_cols, T_max, input_dim, test_df)



_df_plaus = df.copy()
_df_plaus["label"] = 1
_df_plaus = Prepare2Survival(_df_plaus, eos=250)
_df_plaus = clamp_to_tau(_df_plaus, eos=250)
_train_df_plaus, _, _ = split(_df_plaus, random_state=1234)
_train_df_plaus = _train_df_plaus.copy()
_train_df_plaus[feature_cols] = scaler.transform(_train_df_plaus[feature_cols].values)

plaus_matrix = extract_plausibility_matrix(
    _train_df_plaus, feature_cols, editable_features, window)
iso_forest = IsolationForest(n_estimators=100, contamination=0.05, random_state=1234)
iso_forest.fit(plaus_matrix)
print(f"Plausibility IsolationForest fitted on {len(plaus_matrix)} training windows "
      f"({plaus_matrix.shape[1]} editable features).")


_train_mean_np    = plaus_matrix.mean(axis=0)
_train_cov_np     = np.cov(plaus_matrix.T) + 1e-6 * np.eye(plaus_matrix.shape[1])
_train_cov_inv_np = np.linalg.inv(_train_cov_np)
train_mean_t      = torch.tensor(_train_mean_np,    dtype=torch.float32)
train_cov_inv_t   = torch.tensor(_train_cov_inv_np, dtype=torch.float32)
print(f"Mahalanobis tensors ready (train mean shape={train_mean_t.shape}).")



available_units = sorted(test_df["unit_number"].unique().tolist())

# Pre-compute predicted RUL for every test unit (fast forward pass, no grad)
print("Pre-computing predicted RUL for all test units ...")
unit_rul_map = {}
model.eval()
for uid in available_units:
    u_df  = test_df[test_df["unit_number"] == uid]
    last_w = u_df.tail(window)
    if len(last_w) < window:
        unit_rul_map[uid] = None
        continue
    X_u = torch.tensor(last_w[feature_cols].values.astype(np.float32)).unsqueeze(0)
    L_u = torch.tensor([len(last_w)])
    with torch.no_grad():
        h_u = model(X_u, L_u)[0]
        S_u = hazards_to_conditional_survival(h_u)
        unit_rul_map[uid] = round((S_u.sum() * dt).item(), 1)
print("Done.\n")

print("Pipeline: Step 1 = gradient CF  |  Step 2 = Growing Spheres (sparsity)  "
      "|  Step 2.5 = proximity refine  |  Step 3 = Plausibility")
print("Enter unit IDs one at a time. Type 'q' to quit.\n")

while True:
    # Display unit list with predicted RUL each iteration
    print("\n" + "=" * 70)
    print(f"{'Unit':>6}  {'RUL':>7}    " * 6)
    print("-" * 70)
    row_items = []
    for uid in available_units:
        rul_val = unit_rul_map.get(uid)
        rul_str = f"{rul_val:6.1f}" if rul_val is not None else "   N/A"
        row_items.append(f"{uid:>6}: {rul_str}")
    cols = 5
    for i in range(0, len(row_items), cols):
        print("   ".join(row_items[i:i+cols]))
    print("=" * 70)
    raw = input("\nTest unit_id (or 'q'): ").strip()
    if raw == "" or raw.lower() in ("q", "quit", "exit"):
        print("Exiting."); break
    try:
        chosen_unit = type(available_units[0])(raw)
    except (ValueError, TypeError):
        print(f"  '{raw}' is not a valid unit ID."); continue
    if chosen_unit not in available_units:
        print(f"  Unit {chosen_unit} not in test set."); continue

    unit_id  = chosen_unit
    unit_df  = test_df[test_df["unit_number"] == unit_id]
    last_win = unit_df.tail(window)
    if len(last_win) < window:
        print(f"  Only {len(last_win)} rows; need {window}. Skipping."); continue
    decision_time = unit_df["time_in_cycles"].iloc[-1]

    
    print(f"\n[Step 1] Gradient CF for unit {unit_id} ...")
    result = generate_counterfactual_v3(
        model=model, unit_id=unit_id, window_df=last_win,
        feature_cols=feature_cols, dt=dt,
        editable_features=editable_features,
        lower_bounds=lower_bounds, upper_bounds=upper_bounds,
        decision_time=decision_time, steps=500, lambda_dist=0.05,
        lambda_plaus=0.3, train_mean_t=train_mean_t, train_cov_inv_t=train_cov_inv_t,
    )
    n_dense = sum(1 for f in editable_features
                  if np.abs(result["delta"][:, feature_cols.index(f)]).mean() > 1e-4)
    print(f"  Step 1 done: RUL {result['rul_original']:.2f} → {result['rul_counterfactual']:.2f} "
          f"| {n_dense}/{len(editable_features)} features changed (dense)")

    
    print(f"\n[Step 2] Growing Spheres feature selection ...")
    gs = growing_spheres_feature_selection(
        model=model,
        cf_input=result["optimized_input"],
        orig_input=result["original_input"],
        feature_cols=feature_cols,
        editable_features=editable_features,
        dt=dt,
        target_rul=result["target_rul"],
        verbose=True,
    )

    result["optimized_input"]          = gs["optimized_input"]
    result["delta"]                    = gs["delta"]
    result["rul_counterfactual"]       = gs["rul_counterfactual"]
    result["survival_counterfactual"]  = gs["survival_counterfactual"]
    result["hazards_counterfactual"]   = gs["hazards_counterfactual"]
    result["sparse_profile"]           = gs["sparse_profile"]
    result["changed_features"]         = gs["changed_features"]
    result["removed_features"]         = gs["removed_features"]

    print(f"\n  Step 2 sparse CF: RUL {result['rul_original']:.2f} → {result['rul_counterfactual']:.2f}")
    print(f"  Features changed ({len(result['changed_features'])}/{len(editable_features)}): "
          f"{result['changed_features']}")
    print(f"  Features zeroed  ({len(result['removed_features'])}/{len(editable_features)}): "
          f"{result['removed_features']}")

    
    if result["changed_features"]:
        print(f"\n[Step 2.5] Proximity refinement on {len(result['changed_features'])} kept features ...")
        ref = refine_proximity_after_sparsification(
            model=model,
            sparse_cf_input=result["optimized_input"],
            orig_input=result["original_input"],
            feature_cols=feature_cols,
            editable_features=editable_features,
            dt=dt,
            kept_features=result["changed_features"],
            lower_bounds=lower_bounds,
            upper_bounds=upper_bounds,
            target_rul=result["target_rul"],
            train_mean_t=train_mean_t,
            train_cov_inv_t=train_cov_inv_t,
            lambda_plaus=0.3, lr=5e-3, steps=300, verbose=True,
        )
        result["optimized_input"]         = ref["optimized_input"]
        result["delta"]                   = ref["delta"]
        result["rul_counterfactual"]      = ref["rul_counterfactual"]
        result["survival_counterfactual"] = ref["survival_counterfactual"]
        result["hazards_counterfactual"]  = ref["hazards_counterfactual"]
        result["sparse_profile"]          = ref["sparse_profile"]
        result["changed_features"]        = ref["changed_features"]
        print(f"  Refined: RUL {result['rul_original']:.2f} → {result['rul_counterfactual']:.2f}  "
              f"| {len(result['changed_features'])}/{len(editable_features)} features changed")

    
    print(f"\n[Step 3] Plausibility check ...")
    plaus = compute_plausibility_score(
        cf_input=result["optimized_input"],
        iso_forest=iso_forest,
        plaus_matrix=plaus_matrix,
        feature_cols=feature_cols,
        editable_features=editable_features,
    )
    result["plausibility_score"]      = plaus["plausibility_score"]
    result["is_plausible"]            = plaus["is_plausible"]
    result["plausibility_percentile"] = plaus["plausibility_percentile"]

    status = "PLAUSIBLE" if plaus["is_plausible"] else "IMPLAUSIBLE"
    print(f"  Plausibility: {status}  "
          f"(score={plaus['plausibility_score']:.3f}, "
          f"{plaus['plausibility_percentile']:.1f}th percentile of training windows)")

   
    plot_sparse_delta_summary(result, unit_id=unit_id)
    plot_plausibility_report(plaus, plaus_matrix, iso_forest, unit_id=unit_id)
    plot_all_editable_features(
        original_input=result["original_input"],
        counterfactual_input=result["optimized_input"],
        editable_features=editable_features,
        all_feature_cols=feature_cols,
        window_df=last_win, time_col="time_in_cycles",
        unit_id=unit_id, changed_features=result["changed_features"],
        scaler=scaler,
    )
    plot_input_heatmap(result["original_input"], result["optimized_input"],
                       feature_cols, unit_id=unit_id, scaler=scaler)
    plot_feature_and_survival_full_series(
        unit_df=unit_df, window_df=last_win, result=result,
        feature_name="W32", feature_cols=feature_cols,
        decision_time=decision_time, time_col="time_in_cycles", dt=dt,
        scaler=scaler,
    )
    print()
