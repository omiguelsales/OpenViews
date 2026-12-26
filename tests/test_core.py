import numpy as np
import pandas as pd
import pytest

from openviews import data, engine, models
from openviews.expr import evaluate


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    x, z = rng.normal(10, 2, 80), rng.normal(5, 1, 80)
    y = 2 + 0.5 * x - 1.2 * z + rng.normal(0, 1, 80)
    return pd.DataFrame({"y": y, "x": x, "z": z})


def test_ols_matches_matrix_formula(df):
    res = models.ols(df, ["y", "c", "x", "z"])[0]
    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    beta = np.linalg.solve(X.T @ X, X.T @ df.y)
    resid = df.y - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / (len(df) - 3))
    np.testing.assert_allclose(res.params, beta)
    np.testing.assert_allclose(res.bse, se)


def test_robust_ols(df):
    out_w = engine.run(df, "ls y c x z --white")[2]
    assert "White (HC1)" in out_w
    out_nw = engine.run(df, "ls y c x z --nw")[2]
    assert "Newey-West (HAC" in out_nw


def test_lags_and_functions(df):
    assert evaluate("x(-1)", df).iloc[1] == df.x.iloc[0]
    np.testing.assert_allclose(evaluate("dlog(x)", df).iloc[1:], np.diff(np.log(df.x)))
    text = engine.run(df, "ls log(y+20) c x(-1) d(z)")[2]
    assert "Observações: 79" in text


def test_no_arbitrary_code(df):
    with pytest.raises(ValueError):
        evaluate("__import__('os').system('ls')", df)


def test_commands(df):
    for line in ["help", "stats y x", "corr y x z", "adf y", "adf y ct"]:
        assert engine.run(df, line)[2]
    assert "w" in engine.run(df, "genr w = x^2")[2].columns
    with pytest.raises(ValueError):
        engine.run(df, "ls y c x x")


def test_coint(df):
    out = engine.run(df, "coint y x z")[2]
    assert "Engle-Granger" in out
    assert "p-valor (MacKinnon)" in out
    out_ct = engine.run(df, "coint y x z ct")[2]
    assert "constante e tendência" in out_ct
    with pytest.raises(ValueError):
        engine.run(df, "coint y")


def test_arima(df):
    out = engine.run(df, "arima y 1 0 1 6")[2]
    assert "ARIMA(1,0,1)" in out
    assert "Previsão (6 passos à frente, IC 95%)" in out
    assert "t+6" in out
    with pytest.raises(ValueError):
        engine.run(df, "arima y 1 0")


def test_brazilian_csv(tmp_path):
    path = tmp_path / "br.csv"
    path.write_text("Data;PIB real;Taxa\n01/02/2020;1.234,5;4,25\n01/01/2020;1.200,0;4,50\n", encoding="utf-8")
    df = data.read_file(path)
    assert list(df.columns) == ["pib_real", "taxa"]
    assert df.index[0] == pd.Timestamp("2020-01-01")
    assert df.pib_real.iloc[1] == 1234.5 and df.taxa.iloc[0] == 4.5


def test_us_csv(tmp_path):
    path = tmp_path / "us.csv"
    path.write_text("date,a\n2020-01-12,1.5\n2020-02-01,2.5\n")
    df = data.read_file(path)
    assert df.index[0] == pd.Timestamp("2020-01-12") and df.a.sum() == 4


def test_sgs_parser():
    df = data.parse_sgs([{"data": "01/01/2024", "valor": "0.42"}], "sgs433")
    assert df.iloc[0, 0] == 0.42
