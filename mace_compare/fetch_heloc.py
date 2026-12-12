"""Download FICO HELOC from OpenML into the generic data folder (run once).

Rows with the special value -9 ("no bureau record") are dropped; -7/-8 codes are kept.
"""
import os

from sklearn.datasets import fetch_openml

from generic_task import REGISTRY

if __name__ == "__main__":
    path, outcome = REGISTRY["heloc"]
    df = fetch_openml(name="heloc", version=1, as_frame=True, parser="auto").frame
    df[outcome] = df[outcome].astype(int)
    feats = [c for c in df.columns if c != outcome]
    df = df[(df[feats] != -9).all(axis=1)].reset_index(drop=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    df.to_csv(path, index=False)
    print(f"wrote {path}: {df.shape}")
