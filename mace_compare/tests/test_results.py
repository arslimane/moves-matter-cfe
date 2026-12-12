def _row(seed, sample, dist):
    return dict(dataset="d", model="m", method="x", seed=seed, sample=sample, found=1, distance=dist)


def test_merge_keeps_other_seeds(tmp_path):
    from compare import merge_rows
    p = str(tmp_path / "ps.csv")
    merge_rows(p, [_row(0, 0, 0.1)])
    df = merge_rows(p, [_row(1, 0, 0.2)])
    assert len(df) == 2
    assert sorted(df["seed"].tolist()) == [0, 1]


def test_merge_replaces_same_seed(tmp_path):
    from compare import merge_rows
    p = str(tmp_path / "ps.csv")
    merge_rows(p, [_row(0, 0, 0.1)])
    df = merge_rows(p, [_row(0, 0, 0.3)])
    assert len(df) == 1
    assert df["distance"].iloc[0] == 0.3


def test_short_factual_set():
    from compare import evaluate
    from generic_task import GenericTask
    from our_method import RGCF
    task = GenericTask("diabetes", "tree", n_factuals=10_000)
    assert len(task.factuals) < 10_000
    rows = evaluate(task, "our", RGCF(task).generate)
    assert len(rows) == len(task.factuals)


def test_cli_defaults():
    from compare import build_parser
    a = build_parser().parse_args([])
    assert a.out == "_results_ijcai" and a.seeds == [0] and a.tag == "" and a.timeout == 200.0
