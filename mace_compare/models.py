"""Model zoo shared by both task classes (black boxes to be explained)."""

from sklearn.ensemble import RandomForestClassifier

FOREST_N_ESTIMATORS = 10  # MACE's SMT search does not finish on the library-default 100
MODEL_CLASSES = {"tree", "forest", "rf100", "xgb", "mlp", "mlp64"}


def parse_rf(model_class):
    """'rf:<n_trees>:<max_depth|none>' -> (n_trees, max_depth); anything else -> None."""
    if not model_class.startswith("rf:"):
        return None
    _, n, d = model_class.split(":")
    return int(n), (None if d == "none" else int(d))


def valid_model_class(model_class):
    return model_class in MODEL_CLASSES or parse_rf(model_class) is not None


def mace_ok(model_class, scaled_mlp):
    """Can MACE's SMT encoder take this model? (sklearn trees/forests/plain MLPs only)."""
    if model_class == "xgb":
        return False
    if model_class in {"mlp", "mlp64"}:
        return not scaled_mlp
    return True


def build_model(model_class, Xtr, ytr, scale):
    """Fit the non-tree model classes ('tree' is built by each task as before)."""
    rf = parse_rf(model_class)
    if rf is not None:
        return RandomForestClassifier(n_estimators=rf[0], max_depth=rf[1], random_state=0).fit(Xtr, ytr)
    if model_class == "forest":
        return RandomForestClassifier(n_estimators=FOREST_N_ESTIMATORS, random_state=0).fit(Xtr, ytr)
    if model_class == "rf100":
        return RandomForestClassifier(n_estimators=100, random_state=0).fit(Xtr, ytr)
    if model_class == "xgb":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=100, max_depth=6, random_state=0).fit(Xtr, ytr)
    if model_class in {"mlp", "mlp64"}:
        from sklearn.neural_network import MLPClassifier
        hidden = (10, 10) if model_class == "mlp" else (64, 64)
        mlp = MLPClassifier(hidden_layer_sizes=hidden, max_iter=500, random_state=0)
        if not scale:
            return mlp.fit(Xtr, ytr)
        # scaled pipeline: unscaled wide-range features make the raw MLP degenerate
        from sklearn.pipeline import make_pipeline
        from sklearn.preprocessing import StandardScaler
        return make_pipeline(StandardScaler(), mlp).fit(Xtr, ytr)
    raise ValueError(f"unknown model class {model_class}")
