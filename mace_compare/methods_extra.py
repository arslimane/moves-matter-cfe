"""CERTIFAI and DiCE drivers on the MACE bridge (model-agnostic baselines)."""

import os
import sys
import time
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "CounterFactualExplanations_clean", "CERTIFAI"))

from metrics import build_row  # noqa: E402


class _ProbaModel:
    """CERTIFAI(pytorch=False) calls model.predict(X) and argmaxes -> give it proba."""
    def __init__(self, sk):
        self.sk = sk

    def predict(self, X):
        return self.sk.predict_proba(np.asarray(X, dtype=float))


def _rows(task, name, results):
    """results: list of (found, cf_values_or_None, seconds, queries) aligned with factuals."""
    cols = task.input_cols
    out = []
    for sid, (found, cf, secs, q) in enumerate(results):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        out.append(build_row(task, name, sid, factual, cf, found, secs, queries=q))
    return out


def run_certifai(task, generations=3):
    from CERTIFAI import CERTIFAI
    cols = task.input_cols
    env_csv = task.write_env_csv(os.path.join(HERE, "_results", f"env_{task.dataset_name}_{task.model_class}.csv"))
    fac_df = task.factuals[cols + [task.output_col]].copy()

    cert = CERTIFAI(dataset_path=env_csv)
    cert.set_constraints(cert.tab_dataset)
    cert.set_population(cert.tab_dataset)
    cert.set_distance("automatic", cert.tab_dataset)

    t0 = time.perf_counter()
    task.black_box.reset()
    cert.fit(model=_ProbaModel(task.black_box), x=fac_df, pytorch=False,
             classification=True, generations=generations, final_k=1, verbose=False)
    total = time.perf_counter() - t0
    per = total / max(len(fac_df), 1)
    q_per = task.black_box.rows / max(len(fac_df), 1)  # batch fit: no per-factual count

    results = []
    for (sample, counterfacts, _dist) in cert.results:
        if counterfacts:
            cf = task.round_ints(np.asarray(counterfacts[0][:len(cols)], dtype=float))
            factual = sample[cols].values[0].astype(float)
            found = task.predict_row(cf) != task.predict_row(factual)
            results.append((found, cf if found else None, per, q_per))
        else:
            results.append((False, None, per, q_per))
    # cert.results may be shorter if class_specific filtered; pad
    while len(results) < len(task.factuals):
        results.append((False, None, per, q_per))
    return _rows(task, "certifai", results[:len(task.factuals)])


def run_dice(task, total_CFs=1, method="random"):
    import dice_ml
    cols = task.input_cols
    df = task.dataset_obj.data_frame_kurz[cols + [task.output_col]].copy()
    df[task.output_col] = df[task.output_col].astype(int)
    d = dice_ml.Data(dataframe=df, continuous_features=list(cols), outcome_name=task.output_col)
    m = dice_ml.Model(model=task.black_box, backend="sklearn")
    exp = dice_ml.Dice(d, m, method=method)

    results = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        query = pd.DataFrame([factual], columns=list(cols))
        task.black_box.reset()
        t0 = time.perf_counter()
        try:
            res = exp.generate_counterfactuals(query, total_CFs=total_CFs, desired_class="opposite")
            secs = time.perf_counter() - t0
            q = task.black_box.rows  # before our own validity check below
            cf_df = res.cf_examples_list[0].final_cfs_df
            if cf_df is None or len(cf_df) == 0:
                results.append((False, None, secs, q)); continue
            cf = task.round_ints(cf_df[cols].iloc[0].values.astype(float))
            found = task.predict_row(cf) != task.predict_row(factual)
            results.append((found, cf if found else None, secs, q))
        except Exception:
            results.append((False, None, time.perf_counter() - t0, task.black_box.rows))
    return _rows(task, "dice" if method == "random" else f"dice_{method}", results)


def run_nice(task, optimization="sparsity", refine=False):
    """NICE (Brughmans et al.): copy values from the nearest unlike training instance,
    greedily, optimizing `optimization` (sparsity: its default; proximity). Black-box: only predict_proba is used."""
    from nice import NICE
    cols = task.input_cols
    cat = [j for j, c in enumerate(cols) if c in task.nominal_cols]
    num = [j for j in range(len(cols)) if j not in cat]
    explainer = NICE(predict_fn=task.black_box.predict_proba,
                     X_train=task.train_frame[cols].values.astype(float), cat_feat=cat, num_feat=num,
                     y_train=task.train_labels, optimization=optimization, justified_cf=True)
    if refine:  # NICE + our Sparsify/Refine, the same post-processing the RGCF+R policies get
        from our_method import RGCF
        rgcf = RGCF(task, n_grid=getattr(task, "n_grid", 9))
    results = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        task.black_box.reset()
        t0 = time.perf_counter()
        try:
            cf = np.asarray(explainer.explain(factual.reshape(1, -1)), dtype=float).reshape(-1)
            cf = task.round_ints(cf)
            orig = task.round_ints(factual)
            target = 1 - task.predict_row(orig)
            found = task.predict_row(cf) == target
            if refine and found:
                cf = rgcf.refine_cf(orig, cf, target)
            secs, q = time.perf_counter() - t0, task.black_box.rows
            results.append((found, cf if found else None, secs, q))
        except Exception:
            results.append((False, None, time.perf_counter() - t0, task.black_box.rows))
    name = "nice" if optimization == "sparsity" else f"nice_{optimization[:4]}"
    return _rows(task, name + ("_r" if refine else ""), results)


CFRL_TRAIN_STEPS = 20000  # alibi default is 1e5; capped to the RL budget (see ledger ruling)
CFRL_AE_EPOCHS = 50


def run_cfrl(task, seed=0, train_steps=CFRL_TRAIN_STEPS, ae_epochs=CFRL_AE_EPOCHS):
    """CFRL (Samoilescu et al.): alibi CounterfactualRLTabular, PyTorch backend, alibi defaults
    except train_steps. Heterogeneous AE + actor-critic trained on the train split; black-box only."""
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from alibi.explainers import CounterfactualRLTabular
    from alibi.explainers.backends.cfrl_tabular import get_he_preprocessor
    from alibi.models.pytorch.autoencoder import HeAE
    from alibi.models.pytorch.cfrl_models import ADULTEncoder, ADULTDecoder

    torch.manual_seed(seed)
    np.random.seed(seed)
    cols = list(task.input_cols)
    Xtr = task.train_frame[cols].values.astype(float)
    cat = [j for j, c in enumerate(cols) if c in task.nominal_cols]
    num = [j for j in range(len(cols)) if j not in cat]
    levels = {j: np.unique(Xtr[:, j]) for j in cat}

    def to_codes(X):  # nominal values -> 0..k-1 (alibi's label encoding)
        X = np.array(X, dtype=float, copy=True)
        for j in cat:
            X[:, j] = np.clip(np.searchsorted(levels[j], X[:, j]), 0, len(levels[j]) - 1)
        return X

    def from_codes(X):
        X = np.array(X, dtype=float, copy=True)
        for j in cat:
            X[:, j] = levels[j][np.clip(np.rint(X[:, j]).astype(int), 0, len(levels[j]) - 1)]
        return X

    category_map = {j: [str(v) for v in levels[j]] for j in cat}
    Xc = to_codes(Xtr)
    pre, inv = get_he_preprocessor(X=Xc, feature_names=cols, category_map=category_map)
    Xin = pre(Xc).astype(np.float32)

    class _AEData(Dataset):
        def __len__(self):
            return len(Xin)

        def __getitem__(self, i):
            ys = [torch.tensor(Xin[i, :len(num)])] + [torch.tensor(int(Xc[i, j])) for j in cat]
            return torch.tensor(Xin[i]), ys

    latent = 15
    heae = HeAE(encoder=ADULTEncoder(hidden_dim=128, latent_dim=latent),
                decoder=ADULTDecoder(hidden_dim=128, output_dims=[len(num)] + [len(levels[j]) for j in cat]))
    heae.compile(optimizer=torch.optim.Adam(heae.parameters(), lr=1e-3),
                 loss=[nn.MSELoss()] + [nn.CrossEntropyLoss()] * len(cat),
                 loss_weights=[1.0] + [1.0 / max(len(cat), 1)] * len(cat), metrics={})  # dict = multi-head

    task.black_box.reset()
    t0 = time.perf_counter()
    heae.fit(DataLoader(_AEData(), batch_size=128, shuffle=True), epochs=ae_epochs)
    explainer = CounterfactualRLTabular(
        predictor=lambda Z: task.black_box.predict_proba(from_codes(Z)),
        encoder=heae.encoder, decoder=heae.decoder, latent_dim=latent,
        encoder_preprocessor=pre, decoder_inv_preprocessor=inv,
        coeff_sparsity=0.5, coeff_consistency=0.5, feature_names=cols, category_map=category_map,
        immutable_features=[], ranges={}, train_steps=train_steps, num_workers=0,  # Windows: no DataLoader forks
        backend="pytorch", seed=seed)
    explainer.fit(X=Xc)
    train_time, train_queries = time.perf_counter() - t0, task.black_box.rows

    results = []
    for sid in range(len(task.factuals)):
        factual = task.factuals.iloc[sid][cols].values.astype(float)
        target = 1 - int(task.predict_row(factual))
        task.black_box.reset()
        t0 = time.perf_counter()
        try:
            exp = explainer.explain(to_codes(factual.reshape(1, -1)), Y_t=np.array([target]), C=[])  # trained with (empty) conditioning
            cf = task.round_ints(from_codes(exp.data["cf"]["X"]).reshape(-1))
            found = task.predict_row(cf) != task.predict_row(factual)
            results.append((found, cf if found else None, time.perf_counter() - t0, task.black_box.rows))
        except Exception:
            results.append((False, None, time.perf_counter() - t0, task.black_box.rows))
    rows = _rows(task, "cfrl", results)
    for r in rows:
        r.update(train_time=train_time, train_queries=train_queries, seed=seed, train_steps=train_steps)
    return rows
