import zipfile

import numpy as np
import pandas as pd
import pytest
from statsmodels.tsa.stattools import adfuller

from openviews import data, engine, project
from openviews.expr import evaluate


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    x, z = rng.normal(10, 2, 80), rng.normal(5, 1, 80)
    y = 2 + 0.5 * x - 1.2 * z + rng.normal(0, 1, 80)
    return pd.DataFrame({"y": y, "x": x, "z": z})


def test_ols_matches_matrix_formula(df):
    res, dep, regs, cov_type, gaps = engine.fit_ols(df, ["y", "c", "x", "z"])
    assert dep == "y"
    assert regs == ["c", "x", "z"]
    assert cov_type == "nonrobust"
    assert not gaps

    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    y = df.y.to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / (len(df) - 3))
    np.testing.assert_allclose(res.params.to_numpy(), beta)
    np.testing.assert_allclose(res.bse.to_numpy(), se)


def test_ols_with_expressions_matches_manual(df):
    res, dep, regs, _, gaps = engine.fit_ols(df, ["d(y)", "c", "d(x)", "z(-1)"])
    assert dep == "d(y)"
    assert regs == ["c", "d(x)", "z(-1)"]
    assert not gaps
    assert int(res.nobs) == len(df) - 1

    dy = df["y"].diff().iloc[1:].to_numpy()
    dx = df["x"].diff().iloc[1:].to_numpy()
    z_lag = df["z"].shift(1).iloc[1:].to_numpy()
    X = np.column_stack([np.ones(len(dy)), dx, z_lag])
    beta = np.linalg.solve(X.T @ X, X.T @ dy)
    np.testing.assert_allclose(res.params.to_numpy(), beta)


def test_robust_ols(df):
    kind_w, label_w, out_w = engine.run(df, "ls y c x z --white")
    assert kind_w == "text"
    assert "(White)" in label_w
    assert "HC1" in out_w

    # Confere os erros padrão HC1 manualmente
    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ df.y.to_numpy()
    resid = df.y.to_numpy() - X @ beta
    meat = X.T @ np.diag(resid ** 2) @ X
    hc1_cov = (n / (n - k)) * XtX_inv @ meat @ XtX_inv
    se_hc1 = np.sqrt(np.diag(hc1_cov))
    for se in se_hc1:
        assert f"{se:.3f}" in out_w

    kind_nw, label_nw, out_nw = engine.run(df, "ls y c x z --nw")
    assert kind_nw == "text"
    assert "(NW)" in label_nw
    assert "HAC" in out_nw


def test_newey_west_matches_manual(df):
    res, _, _, cov_type, _ = engine.fit_ols(df, ["y", "c", "x", "z", "--nw"])
    assert cov_type == "HAC"

    X = np.column_stack([np.ones(len(df)), df.x.to_numpy(), df.z.to_numpy()])
    y = df.y.to_numpy()
    n = len(y)
    L = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

    # Newey-West com núcleo de Bartlett, sem correção de pequena amostra
    scores = X * resid[:, None]
    S = scores.T @ scores
    for lag in range(1, L + 1):
        weight = 1.0 - lag / (L + 1)
        gamma = scores[lag:].T @ scores[:-lag]
        S = S + weight * (gamma + gamma.T)
    nw_cov = XtX_inv @ S @ XtX_inv
    se_nw = np.sqrt(np.diag(nw_cov))

    np.testing.assert_allclose(res.params.to_numpy(), beta)
    np.testing.assert_allclose(res.bse.to_numpy(), se_nw)


def test_lags_and_functions(df):
    assert evaluate("x(-1)", df).iloc[1] == df.x.iloc[0]
    np.testing.assert_allclose(evaluate("dlog(x)", df).iloc[1:], np.diff(np.log(df.x)))
    text = engine.run(df, "ls log(y+20) c x(-1) d(z)")[2]
    assert "No. Observations:                  79" in text


def test_no_arbitrary_code(df):
    with pytest.raises(ValueError):
        evaluate("__import__('os').system('ls')", df)
    for cmd in [
        "genr z = ().__class__",
        "genr z = __import__('os')",
        "genr z = np.sum(x)",
    ]:
        with pytest.raises(ValueError):
            engine.run(df, cmd)


def test_genr_and_expressions_everywhere(df):
    out_df = engine.run(df, "genr w = x^2")[2]
    np.testing.assert_allclose(out_df["w"], df["x"] ** 2)

    out_df = engine.run(df, "genr dx = d(x)")[2]
    np.testing.assert_allclose(out_df["dx"].iloc[1:], np.diff(df["x"]))

    out_df = engine.run(df, "genr dlx = dlog(x)")[2]
    np.testing.assert_allclose(out_df["dlx"].iloc[1:], np.diff(np.log(df["x"])))

    out_df = engine.run(df, "genr lx1 = x(-1)")[2]
    assert out_df["lx1"].iloc[1] == df["x"].iloc[0]

    assert "d(x)" in engine.run(df, "adf d(x) ct")[2]
    assert "d(x)" in engine.run(df, "stats d(x) dlog(x)")[2]
    assert engine.run(df, "plot d(x) y")[2][0].name == "d(x)"
    assert engine.run(df, "arima d(y) 1 0 0 6")[0] == "forecast"

    with pytest.raises(ValueError, match="Série não encontrada: nao_existe"):
        engine.run(df, "ls y c nao_existe")


def test_adf_schwarz_and_aic_match_statsmodels():
    rng = np.random.default_rng(123)
    n = 120
    rw = np.cumsum(rng.normal(0, 1, n))
    ar1 = np.zeros(n)
    for t in range(1, n):
        ar1[t] = 0.6 * ar1[t - 1] + rng.normal(0, 1)
    syn = pd.DataFrame({"rw": rw, "ar1": ar1})

    for col in ("rw", "ar1"):
        for crit_cmd, autolag, label in [("bic", "BIC", "Schwarz"), ("aic", "AIC", "AIC")]:
            cmd = f"adf {col} c" if crit_cmd == "bic" else f"adf {col} c aic"
            out = engine.run(syn, cmd)[2]
            stat, pvalue, usedlag, _, _, _ = adfuller(
                syn[col], regression="c", autolag=autolag, result_object=False
            )
            assert f"critério: {label}" in out
            assert f"Defasagens ({label}): {usedlag}" in out
            assert f"{stat:.4f}" in out
            assert f"{pvalue:.4f}" in out

    with pytest.raises(ValueError):
        engine.run(syn, "adf rw c invalido")


def test_gaps_and_contiguous(df):
    # NaN só no início (gerado por d()) deve funcionar normalmente
    assert "d(y)" in engine.run(df, "adf d(y) c")[2]

    # NaN no meio deve falhar nos testes de série temporal
    gapped = df.copy()
    gapped.loc[10, "y"] = np.nan
    for cmd in [
        "adf y c",
        "arima y 1 0 0 4",
        "correl y 10",
        "coint y x z",
        "var y x 1",
        "irf y x 1 4",
        "fevd y x 1 4",
        "granger y x 2",
    ]:
        with pytest.raises(ValueError, match="valores faltando no meio da amostra"):
            engine.run(gapped, cmd)

    # ls descarta buracos e mostra aviso
    out = engine.run(gapped, "ls y c x z")[2]
    assert "Aviso: a amostra tem buracos; testes de autocorrelação exigem cautela." in out


def test_commands(df):
    for line in ["help", "stats y x", "corr y x z", "adf y", "adf y ct"]:
        assert engine.run(df, line)[2]
    assert "w" in engine.run(df, "genr w = x^2")[2].columns
    with pytest.raises(ValueError):
        engine.run(df, "ls y c x x")


def test_coint(df):
    out = engine.run(df, "coint y x z")[2]
    assert "Engle-Granger" in out
    assert "p-valor:" in out
    out_ct = engine.run(df, "coint y x z ct")[2]
    assert "trend: ct" in out_ct
    with pytest.raises(ValueError):
        engine.run(df, "coint y")


def test_arima(df):
    kind, label, (text, plot_data) = engine.run(df, "arima y 1 0 1 6")
    assert kind == "forecast"
    assert "ARIMA(1,0,1)" in label
    assert "Previsão (6 passos — IC 95%)" in text
    assert len(plot_data["mean"]) == 6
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


def test_project_roundtrip_dates_missing_and_accents(tmp_path):
    idx = pd.date_range("2024-01-01", periods=5, freq="MS", name="data")
    df = pd.DataFrame(
        {
            "consumo": [10.5, np.nan, 12.0, 13.25, 14.0],
            "produção": [100.0, 102.5, 103.0, np.nan, 108.0],
        },
        index=idx,
    )
    # Adiciona uma série derivada como genr faria
    df = engine.run(df, "genr d_consumo = d(consumo)")[2]
    results = [
        {"title": "Estatísticas — descrição", "text": "Média de produção: 103,375\nAção concluída."},
    ]
    history = [
        "genr d_consumo = d(consumo)",
        "stats produção",
    ]
    ov_path = tmp_path / "sessão_econômica.ov"
    project.save_project(ov_path, df, results, history)

    loaded_df, loaded_results, loaded_history, meta = project.load_project(ov_path)
    assert meta["format"] == "openviews-project"
    assert isinstance(loaded_df.index, pd.DatetimeIndex)
    assert loaded_df.index.name == "data"
    pd.testing.assert_frame_equal(loaded_df, df, check_freq=False)
    assert loaded_results == results
    assert loaded_history == history

    # Garante que é zip puro com meta.json e data.csv (sem pickle)
    with zipfile.ZipFile(ov_path, "r") as zf:
        assert set(zf.namelist()) == {"meta.json", "data.csv"}


def test_project_invalid_file_raises(tmp_path):
    bad = tmp_path / "corrompido.ov"
    bad.write_text("nao eh um zip", encoding="utf-8")
    with pytest.raises(ValueError, match="inválido ou corrompido"):
        project.load_project(bad)

    incomplete = tmp_path / "incompleto.ov"
    with zipfile.ZipFile(incomplete, "w") as zf:
        zf.writestr("meta.json", "{}")
    with pytest.raises(ValueError, match="incompleto"):
        project.load_project(incomplete)
