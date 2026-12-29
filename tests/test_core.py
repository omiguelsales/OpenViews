import json
import zipfile

from linearmodels.panel import FirstDifferenceOLS, PanelOLS, PooledOLS, RandomEffects
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller

from openviews import benchmark_openviews, data, engine, project
from openviews.equation import EquationResult
from openviews.expr import evaluate
from openviews.panel import PanelResult


@pytest.fixture
def df():
    rng = np.random.default_rng(1)
    x, z = rng.normal(10, 2, 80), rng.normal(5, 1, 80)
    y = 2 + 0.5 * x - 1.2 * z + rng.normal(0, 1, 80)
    return pd.DataFrame({"y": y, "x": x, "z": z})


@pytest.fixture
def panel_df():
    rng = np.random.default_rng(42)
    entities = ["Niteroi", "Sao_Goncalo", "Marica", "Rio", "Duque", "Nova_Iguacu"]
    years = [2018, 2019, 2020, 2021, 2022, 2023]
    rows = []
    for i, ent in enumerate(entities):
        alpha_i = i * 1.5
        for t in years:
            x = rng.normal(10, 2)
            z = rng.normal(5, 1)
            y = 3.0 + alpha_i + 0.2 * (t - 2018) + 1.2 * x - 0.5 * z + rng.normal(0, 0.8)
            rows.append({"municipio": ent, "ano": t, "y": y, "x": x, "z": z})
    return pd.DataFrame(rows)


def test_ols_matches_matrix_formula(df):
    res, dep, regs, cov_type, gaps, w_name = engine.fit_ols(df, ["y", "c", "x", "z"])
    assert dep == "y"
    assert regs == ["c", "x", "z"]
    assert cov_type == "nonrobust"
    assert w_name is None
    assert not gaps

    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    y = df.y.to_numpy()
    beta = np.linalg.solve(X.T @ X, X.T @ y)
    resid = y - X @ beta
    se = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * (resid @ resid) / (len(df) - 3))
    np.testing.assert_allclose(res.params.to_numpy(), beta)
    np.testing.assert_allclose(res.bse.to_numpy(), se)


def test_ols_with_expressions_matches_manual(df):
    res, dep, regs, _, gaps, _ = engine.fit_ols(df, ["d(y)", "c", "d(x)", "z(-1)"])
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


def test_wls_matches_manual_and_errors(df):
    rng = np.random.default_rng(99)
    w = rng.uniform(0.5, 3.0, size=len(df))
    work = df.copy()
    work["w"] = w

    kind, _, eq = engine.run(work, "ls y c x z --wls w")
    assert kind == "equation"
    assert "MQO ponderado (pesos: w)" in eq.summary_text()
    assert "PONDERADOS" in eq.summary_text()

    X = np.column_stack([np.ones(len(work)), work["x"].to_numpy(), work["z"].to_numpy()])
    y = work["y"].to_numpy()
    W = np.diag(w)
    XtWX_inv = np.linalg.inv(X.T @ W @ X)
    beta_manual = XtWX_inv @ (X.T @ W @ y)
    resid_manual = y - X @ beta_manual
    s2 = (resid_manual.T @ W @ resid_manual) / (len(y) - X.shape[1])
    se_manual = np.sqrt(np.diag(s2 * XtWX_inv))

    np.testing.assert_allclose(eq.params, beta_manual, rtol=1e-7, atol=1e-7)
    np.testing.assert_allclose(eq.bse, se_manual, rtol=1e-7, atol=1e-7)

    with pytest.raises(ValueError, match="não pode ser combinada"):
        engine.run(work, "ls y c x z --wls w --white")

    bad_zero = work.copy()
    bad_zero.loc[0, "w"] = 0.0
    with pytest.raises(ValueError, match="estritamente positivos"):
        engine.run(bad_zero, "ls y c x z --wls w")

    bad_neg = work.copy()
    bad_neg.loc[0, "w"] = -1.0
    with pytest.raises(ValueError, match="estritamente positivos"):
        engine.run(bad_neg, "ls y c x z --wls w")

    bad_nan = work.copy()
    bad_nan.loc[0, "w"] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        engine.run(bad_nan, "ls y c x z --wls w")


def test_trend_and_seas_expressions():
    idx_m = pd.date_range("2020-01-01", periods=12, freq="MS")
    df_m = pd.DataFrame({"y": np.arange(12, dtype=float)}, index=idx_m)
    trend_m = evaluate("@trend", df_m)
    np.testing.assert_allclose(trend_m.to_numpy(), np.arange(12, dtype=float))
    s1 = evaluate("@seas(1)", df_m)
    assert s1.iloc[0] == 1.0 and s1.iloc[1:].sum() == 0.0
    s12 = evaluate("@seas(12)", df_m)
    assert s12.iloc[11] == 1.0 and s12.iloc[:11].sum() == 0.0

    idx_q = pd.date_range("2020-01-01", periods=8, freq="QS")
    df_q = pd.DataFrame({"y": np.arange(8, dtype=float)}, index=idx_q)
    q2 = evaluate("@seas(2)", df_q)
    assert list(q2.to_numpy()) == [0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]

    df_int = pd.DataFrame({"y": np.arange(6, dtype=float)})
    with pytest.raises(ValueError, match="índice de datas"):
        evaluate("@seas(1)", df_int)

    with pytest.raises(ValueError, match="não permitida"):
        evaluate("@foo", df_m)

    kind, _, eq = engine.run(df_m, "ls y c @trend @seas(1) @seas(2)")
    assert kind == "equation"
    assert eq.nobs == 12


def test_smpl_monthly_quarterly_annual_integer_and_lag_edge(tmp_path):
    # Inteiro
    rng = np.random.default_rng(17)
    df_int = pd.DataFrame({
        "y": rng.normal(0, 1, 30),
        "x": rng.normal(0, 1, 30),
    })
    _, _, spec_pos = engine.run(df_int, "smpl 5 20")
    eq_sub = engine.run(df_int, "ls y c x", sample=spec_pos)[2]
    assert eq_sub.nobs == 16
    assert "obs 5 a 20" in eq_sub.summary_text()

    # Mensal + defasagem na borda avaliada na base completa
    idx_m = pd.date_range("2020-01-01", periods=12, freq="MS", name="data")
    y_m = np.arange(1, 13, dtype=float) * 2.0
    x_m = np.arange(10, 22, dtype=float)
    df_m = pd.DataFrame({"y": y_m, "x": x_m}, index=idx_m)

    _, _, spec_m = engine.run(df_m, "smpl 2020m3 2020m6", sample=engine.default_sample())
    eq_m = engine.run(df_m, "ls y c x(-1)", sample=spec_m)[2]
    assert eq_m.nobs == 4
    # Confere manualmente a primeira linha (2020-03 usa x de 2020-02, índice 1)
    manual_df = pd.DataFrame(
        {"y": y_m, "x_lag1": pd.Series(x_m).shift(1).to_numpy()},
        index=idx_m,
    ).loc["2020-03-01":"2020-06-01"]
    X_man = sm.add_constant(manual_df["x_lag1"])
    ref_m = sm.OLS(manual_df["y"], X_man).fit()
    np.testing.assert_allclose(eq_m.params, ref_m.params.to_numpy())

    # Trimestral
    idx_q = pd.date_range("2020-01-01", periods=8, freq="QS", name="data")
    df_q = pd.DataFrame({"y": np.arange(8, dtype=float), "x": np.linspace(1, 8, 8)}, index=idx_q)
    _, _, spec_q = engine.run(df_q, "smpl 2020q2 2021q1")
    eq_q = engine.run(df_q, "ls y c x", sample=spec_q)[2]
    assert eq_q.nobs == 4

    # Anual
    idx_a = pd.date_range("2015-01-01", periods=10, freq="YS", name="data")
    df_a = pd.DataFrame({"y": np.arange(10, dtype=float), "x": np.arange(10, dtype=float) * 1.5}, index=idx_a)
    _, _, spec_a = engine.run(df_a, "smpl 2017 2021")
    eq_a = engine.run(df_a, "ls y c x", sample=spec_a)[2]
    assert eq_a.nobs == 5

    # smpl all
    _, _, spec_all = engine.run(df_m, "smpl all")
    assert spec_all == {"mode": "all"}

    # Erros claros
    with pytest.raises(ValueError, match="posterior"):
        engine.run(df_m, "smpl 2020m8 2020m3")
    with pytest.raises(ValueError, match="fora do intervalo"):
        engine.run(df_m, "smpl 2030m1 2030m3")

    # Ida e volta no .ov (válido e inválido)
    ov_path = tmp_path / "amostra.ov"
    project.save_project(ov_path, df_m, sample_spec=spec_m)
    _, _, _, meta = project.load_project(ov_path)
    assert meta["sample_spec"] == spec_m

    bad_ov = tmp_path / "amostra_invalida.ov"
    project.save_project(bad_ov, df_m)
    tmp_bad = tmp_path / "bad_meta.ov"
    with zipfile.ZipFile(bad_ov, "r") as zin, zipfile.ZipFile(tmp_bad, "w") as zout:
        meta_corrupt = json.loads(zin.read("meta.json").decode("utf-8"))
        meta_corrupt["sample_spec"] = {"mode": "pos", "start_pos": -5, "end_pos": 2}
        zout.writestr("meta.json", json.dumps(meta_corrupt))
        zout.writestr("data.csv", zin.read("data.csv"))
    _, _, _, meta_loaded = project.load_project(tmp_bad)
    assert meta_loaded["sample_spec"] is None


def test_robust_ols(df):
    kind_w, label_w, eq_w = engine.run(df, "ls y c x z --white")
    assert kind_w == "equation"
    assert isinstance(eq_w, EquationResult)
    assert "(White)" in label_w
    out_w = eq_w.summary_text()
    assert "White (HC1)" in out_w

    X = np.column_stack([np.ones(len(df)), df.x, df.z])
    n, k = X.shape
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ df.y.to_numpy()
    resid = df.y.to_numpy() - X @ beta
    meat = X.T @ np.diag(resid ** 2) @ X
    hc1_cov = (n / (n - k)) * XtX_inv @ meat @ XtX_inv
    se_hc1 = np.sqrt(np.diag(hc1_cov))
    np.testing.assert_allclose(eq_w.bse, se_hc1)

    kind_nw, label_nw, eq_nw = engine.run(df, "ls y c x z --nw")
    assert kind_nw == "equation"
    assert isinstance(eq_nw, EquationResult)
    assert "(NW)" in label_nw
    assert "Newey-West (HAC)" in eq_nw.summary_text()


def test_newey_west_matches_manual(df):
    res, _, _, cov_type, _, _ = engine.fit_ols(df, ["y", "c", "x", "z", "--nw"])
    assert cov_type == "HAC"

    X = np.column_stack([np.ones(len(df)), df.x.to_numpy(), df.z.to_numpy()])
    y = df.y.to_numpy()
    n = len(y)
    L = max(1, int(np.floor(4 * (n / 100) ** (2 / 9))))
    XtX_inv = np.linalg.inv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    resid = y - X @ beta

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


def test_equation_diagnostics_forecast_and_wald(df):
    kind, _, eq = engine.run(df, "ls y c x z")
    assert kind == "equation"
    assert eq.nobs == 80
    assert "Variável dependente: y" in eq.summary_text()

    for cmd in [
        "bg 2",
        "bp",
        "white",
        "arch 2",
        "jb",
        "vif",
        "reset 2",
        "chow 40",
        "cusum",
        "cusumsq",
        "forecast static",
        "wald x = 0.5",
    ]:
        k, _, out = engine.run(df, cmd, last_eq=eq)
        assert k == "text"
        assert isinstance(out, str) and len(out) > 10

    with pytest.raises(ValueError, match="Nenhuma equação estimada"):
        engine.run(df, "bg 2")

    fc = eq.forecast("static")
    err = np.asarray(eq.y_actual) - np.asarray(eq.fitted)
    np.testing.assert_allclose(fc["rmse"], np.sqrt(np.mean(err ** 2)))
    np.testing.assert_allclose(fc["mae"], np.mean(np.abs(err)))


def test_equation_compact_mode(df):
    res, dep, regs, cov_type, gaps, w_name = engine.fit_ols(df, ["y", "c", "x", "z"])
    eq_full = EquationResult.from_statsmodels(
        res, dep, regs, cov_type, gaps, compact_threshold=10_000, weights_name=w_name
    )
    eq_compact = EquationResult.from_statsmodels(
        res, dep, regs, cov_type, gaps, compact_threshold=10, weights_name=w_name
    )

    assert eq_compact.extra.get("compact") is True
    assert eq_compact.y_actual == []
    assert eq_compact.fitted == []
    assert eq_compact.resid == []
    np.testing.assert_allclose(eq_compact.params, eq_full.params)
    np.testing.assert_allclose(eq_compact.bse, eq_full.bse)
    np.testing.assert_allclose(eq_compact.r2, eq_full.r2)
    with pytest.raises(ValueError, match="modo compacto"):
        eq_compact.breusch_godfrey(2)


def test_panel_structure_and_duplicates(panel_df):
    kind, _, spec = engine.run(panel_df, "panelset municipio ano")
    assert kind == "panel_spec"
    assert spec["n_entities"] == 6
    assert spec["n_periods"] == 6
    assert spec["balanced"] is True
    assert "Balanceado" in spec["text"]

    unbal = panel_df.iloc[1:].copy()
    _, _, spec_u = engine.run(unbal, "panelset municipio ano")
    assert spec_u["balanced"] is False
    assert "Desbalanceado" in spec_u["text"]

    dup = pd.concat([panel_df, panel_df.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="duplicatas"):
        engine.run(dup, "panelset municipio ano")


def test_panel_models_match_linearmodels(panel_df):
    _, _, spec = engine.run(panel_df, "panelset municipio ano")

    mi = panel_df.set_index(["municipio", "ano"]).sort_index()
    y = mi["y"].astype(float)
    X = sm.add_constant(mi[["x", "z"]].astype(float))
    X_noconst = mi[["x", "z"]].astype(float)

    ref_pooled = PooledOLS(y, X).fit(cov_type="unadjusted")
    kind, _, res_pooled = engine.run(panel_df, "panel y c x z --pooled", panel_spec=spec)
    assert kind == "panel"
    assert isinstance(res_pooled, PanelResult)
    np.testing.assert_allclose(res_pooled.params, ref_pooled.params.to_numpy())
    np.testing.assert_allclose(res_pooled.bse, ref_pooled.std_errors.to_numpy())

    ref_fe = PanelOLS(y, X, entity_effects=True).fit(cov_type="clustered", cluster_entity=True)
    _, _, res_fe = engine.run(panel_df, "panel y c x z --fe --cluster_entity", panel_spec=spec)
    np.testing.assert_allclose(res_fe.params, ref_fe.params.to_numpy())
    np.testing.assert_allclose(res_fe.bse, ref_fe.std_errors.to_numpy())
    assert res_fe.f_pool is not None

    ref_tw = PanelOLS(y, X, entity_effects=True, time_effects=True).fit(cov_type="unadjusted")
    _, _, res_tw = engine.run(panel_df, "panel y c x z --fe_both", panel_spec=spec)
    np.testing.assert_allclose(res_tw.params, ref_tw.params.to_numpy())

    ref_re = RandomEffects(y, X).fit(cov_type="unadjusted")
    _, _, res_re = engine.run(panel_df, "panel y c x z --re", panel_spec=spec)
    np.testing.assert_allclose(res_re.params, ref_re.params.to_numpy())

    ref_fd = FirstDifferenceOLS(y, X_noconst).fit(cov_type="unadjusted")
    _, _, res_fd = engine.run(panel_df, "panel y x z --fd", panel_spec=spec)
    np.testing.assert_allclose(res_fd.params, ref_fd.params.to_numpy())
    np.testing.assert_allclose(res_fd.bse, ref_fd.std_errors.to_numpy())

    with pytest.raises(ValueError, match="Constante \\(c\\) não é permitida"):
        engine.run(panel_df, "panel y c x z --fd", panel_spec=spec)

    kind_h, _, out_h = engine.run(panel_df, "hausman", panel_spec=spec, last_panel=res_fe)
    assert kind_h == "text"
    assert "Teste de Hausman" in out_h

    res_reloaded = PanelResult.from_dict(res_fe.to_dict())
    np.testing.assert_allclose(res_reloaded.params, res_fe.params)

    with pytest.raises(ValueError, match="Estrutura de painel não definida"):
        engine.run(panel_df, "panel y c x z --fe")


def test_project_roundtrip_panel_spec_and_results(panel_df, tmp_path):
    _, _, spec = engine.run(panel_df, "panelset municipio ano")
    _, _, res_fe = engine.run(panel_df, "panel y c x z --fe --cluster_entity", panel_spec=spec)

    ov_path = tmp_path / "painel_rj.ov"
    project.save_project(
        ov_path,
        panel_df,
        results=[],
        history=["panelset municipio ano", "panel y c x z --fe --cluster_entity"],
        equations=[],
        panel_spec=spec,
        panels=[res_fe],
    )

    loaded_df, _, loaded_history, meta = project.load_project(ov_path)
    assert loaded_df["municipio"].iloc[0] == "Niteroi"
    assert meta["panel_spec"]["id_col"] == "municipio"
    assert meta["panel_spec"]["time_col"] == "ano"
    assert meta["panel_spec"]["balanced"] is True
    assert len(meta["panels"]) == 1
    p_loaded = PanelResult.from_dict(meta["panels"][0])
    np.testing.assert_allclose(p_loaded.params, res_fe.params)
    np.testing.assert_allclose(p_loaded.bse, res_fe.bse)
    assert loaded_history == ["panelset municipio ano", "panel y c x z --fe --cluster_entity"]


def test_project_roundtrip_deflate_and_stored(tmp_path):
    idx = pd.date_range("2024-01-01", periods=12, freq="MS", name="data")
    rng = np.random.default_rng(5)
    df = pd.DataFrame(
        {
            "consumo": np.arange(12, dtype=float) * 2 + rng.normal(0, 0.5, 12),
            "produção": np.linspace(100.0, 120.0, 12),
        },
        index=idx,
    )
    df = engine.run(df, "genr d_consumo = d(consumo)")[2]
    eq = engine.run(df, "ls consumo c produção")[2]
    results = [
        {"title": "Estatísticas — descrição", "text": "Ação concluída."},
    ]
    history = [
        "genr d_consumo = d(consumo)",
        "ls consumo c produção",
    ]

    for comp, expected_zip in [("DEFLATE", zipfile.ZIP_DEFLATED), ("STORED", zipfile.ZIP_STORED)]:
        ov_path = tmp_path / f"sessão_{comp.lower()}.ov"
        project.save_project(ov_path, df, results, history, equations=[eq], compression=comp)

        loaded_df, loaded_results, loaded_history, meta = project.load_project(ov_path)
        assert meta["format"] == "openviews-project"
        assert meta["compression"] == comp
        assert isinstance(loaded_df.index, pd.DatetimeIndex)
        assert loaded_df.index.name == "data"
        pd.testing.assert_frame_equal(loaded_df, df, check_freq=False)
        assert loaded_results == results
        assert loaded_history == history
        assert len(meta["equations"]) == 1
        eq2 = EquationResult.from_dict(meta["equations"][0])
        np.testing.assert_allclose(eq2.params, eq.params)
        np.testing.assert_allclose(eq2.resid, eq.resid)

        with zipfile.ZipFile(ov_path, "r") as zf:
            assert set(zf.namelist()) == {"meta.json", "data.csv"}
            info = zf.getinfo("data.csv")
            assert info.compress_type == expected_zip

    with pytest.raises(ValueError, match="compressão desconhecida"):
        project.save_project(tmp_path / "invalido.ov", df, compression="LZMA")


def test_benchmark_regression_light(tmp_path):
    records = benchmark_openviews.run_benchmark(
        sizes=[200],
        work_dir=tmp_path / "bench",
        max_ov_rows=1_000,
        keep_files=False,
        compression="STORED",
    )
    assert len(records) == 1
    rec = records[0]
    assert rec["rows"] == 200
    assert rec["status"] == "ok"
    assert rec["nobs"] == 200
    assert rec["csv_read_seconds"] >= 0
    assert rec["engine_run_seconds"] >= 0
    assert rec["ov_write_seconds"] is not None
    assert rec["ov_read_seconds"] is not None
    assert rec["tracemalloc_peak_mb"] >= 0


def test_lags_and_functions(df):
    assert evaluate("x(-1)", df).iloc[1] == df.x.iloc[0]
    np.testing.assert_allclose(evaluate("dlog(x)", df).iloc[1:], np.diff(np.log(df.x)))
    eq = engine.run(df, "ls log(y+20) c x(-1) d(z)")[2]
    assert isinstance(eq, EquationResult)
    assert eq.nobs == 79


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
    assert "d(y)" in engine.run(df, "adf d(y) c")[2]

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

    eq = engine.run(gapped, "ls y c x z")[2]
    assert "Aviso: a amostra tem buracos; testes de autocorrelação exigem cautela." in eq.summary_text()


def test_commands(df):
    for line in ["help", "stats y x", "corr y x z", "adf y", "adf y ct"]:
        assert engine.run(df, line)[2]
    help_text = engine.run(df, "help")[2]
    for token in ("panelset", "panel", "hausman", "--cluster_entity", "--fd", "smpl", "@trend", "@seas", "--wls"):
        assert token in help_text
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


def test_csv_preserves_text_id_for_panel(tmp_path):
    path = tmp_path / "painel_texto.csv"
    path.write_text(
        "municipio;ano;y;x\n"
        "Niteroi;2020;10,5;2,0\n"
        "Niteroi;2021;11,0;2,5\n"
        "Marica;2020;9,0;1,5\n"
        "Marica;2021;9,8;1,8\n",
        encoding="utf-8-sig",
    )
    df = data.read_file(path)
    assert list(df.columns) == ["municipio", "ano", "y", "x"]
    assert df["municipio"].iloc[0] == "Niteroi"
    kind, _, spec = engine.run(df, "panelset municipio ano")
    assert kind == "panel_spec"
    assert spec["n_entities"] == 2
    assert spec["balanced"] is True

    only_text = tmp_path / "so_texto.csv"
    only_text.write_text("a;b\nfoo;bar\n", encoding="utf-8")
    with pytest.raises(ValueError, match="nenhuma coluna numérica"):
        data.read_file(only_text)


def test_sgs_parser():
    df = data.parse_sgs([{"data": "01/01/2024", "valor": "0.42"}], "sgs433")
    assert df.iloc[0, 0] == 0.42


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


def test_project_rejects_oversized_csv_in_zip(tmp_path):
    ov_path = tmp_path / "bomba.ov"
    meta = (
        '{"format":"openviews-project","format_version":1,'
        '"index_type":"range","index_name":null,"columns":["a"],'
        '"string_columns":[],"results":[],"equations":[],"history":[]}'
    )
    huge_csv = "a\n" + ("0\n" * 50_000)

    with zipfile.ZipFile(ov_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("meta.json", meta)
        zf.writestr("data.csv", huge_csv)

    with pytest.raises(ValueError, match="grande demais"):
        project.load_project(ov_path, max_csv_bytes=10_000)
