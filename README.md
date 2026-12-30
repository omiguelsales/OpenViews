# OpenViews

Programa de econometria de código aberto (GPL-3). Versão **0.7.1**.

Interface desktop inspirada no EViews, feita em Python com PySide6, Pandas, NumPy, Statsmodels, Linearmodels e Matplotlib. Suporta projetos próprios (`.ov`), arquivos CSV (padrão brasileiro e americano), Excel (`.xlsx`/`.xlsm`) e importação direta de séries do Banco Central do Brasil (API SGS).

## Como rodar

Precisa do Python 3.10 ou mais novo ([https://www.python.org](https://www.python.org)). Na instalação no Windows, marque "Add Python to PATH".

- **Windows:** dê dois cliques em `iniciar_windows.bat`. A primeira vez demora, porque baixa as bibliotecas.
- **Mac:** abra o Terminal, digite `bash ` (com espaço), arraste o arquivo `iniciar_mac.command` para a janela e aperte Enter. No Mac, use Cmd no lugar de Ctrl e o menu Ajuda no lugar de F1.
- **Linux:**
  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python main.py
  ```

## Primeiro teste

Vá em **Arquivo > Carregar dados de exemplo** (dados fictícios) e digite na barra de comandos:

```text
smpl 2016m1 2023m12
ls consumo c renda juros
ls consumo c @trend @seas(1) @seas(2) @seas(3)
ls consumo c renda juros --wls peso
ls consumo c renda juros --white
ls consumo c renda juros --nw
adf renda
coint consumo renda juros
arima consumo 1 0 1 12
correl consumo 20
var consumo renda juros
irf consumo renda juros 1 10
fevd consumo renda juros 1 10
granger consumo renda 4
genr lr = log(renda)
plot consumo renda
smpl all
```

Para **Dados em painel**, abra um arquivo com colunas de unidade e tempo (ex.: `municipio` e `ano`) e execute:

```text
panelset municipio ano
panel y c x z --fe --cluster_entity
panel y x z --fd
hausman
```

`help` ou F1 mostra todos os comandos.

## Comandos disponíveis

| Comando | Descrição |
| :--- | :--- |
| `smpl [início fim \| all]` | Define ou exibe a amostra ativa (datas como `2010`, `2010m3`, `2010q2`, `2010-03`, `2010-03-15` ou posições inteiras a partir de `1`) |
| `ls y c x1 x2` | Regressão por MQO (`c` = constante) |
| `ls y c x1 x2 --wls w` | MQO ponderado (WLS) com pesos positivos `w` (diagnósticos usam resíduos ponderados; não combina com `--white`/`--nw`) |
| `ls y c x1 x2 --white` | MQO com erros padrão robustos de White (HC1) |
| `ls y c x1 x2 --nw` | MQO com erros padrão Newey-West (HAC) |
| `panelset id tempo` | Define e valida a estrutura do painel (balanceado/desbalanceado, duplicatas) |
| `panel y [c] x1 x2 [--met] [--se]` | Estima painel (`--pooled`, `--fe`, `--fe_time`, `--fe_both`, `--re`, `--fd`) e erros (`--unadjusted`, `--robust`, `--cluster_entity`, `--cluster_time`, `--cluster_both`) |
| `hausman` | Teste de Hausman (Efeitos Fixos vs. Efeitos Aleatórios) sobre a última estimação de painel |
| `genr z = expressão` | Cria uma nova série transformada sobre a base completa |
| `adf x [n\|c\|ct]` | Teste de raiz unitária de Dickey-Fuller Aumentado |
| `coint y x1 [x2 ...] [c\|ct]` | Teste de cointegração de Engle-Granger |
| `arima y p d q [h]` | Modelo ARIMA(p,d,q) com previsão de `h` passos (padrão: 12), IC 95% e gráfico |
| `correl y [lags]` | Correlograma ACF/PACF com tabela Ljung-Box e gráficos lado a lado |
| `var y1 y2 ... [lags]` | Modelo VAR no estilo EViews (sem `lags`, seleciona automaticamente pelo menor AIC) |
| `irf y1 y2 ... [lags] [h]` | Função Impulso-Resposta do VAR (tabela e grade de gráficos com IC 95%) |
| `fevd y1 y2 ... [lags] [h]` | Decomposição da Variância do Erro de Previsão do VAR (em %) |
| `granger y x [maxlag]` | Teste de Causalidade de Granger (`x` Granger-causa `y`?) |
| `stats [x y ...]` | Estatísticas descritivas |
| `corr [x y ...]` | Matriz de correlação |
| `plot x [y ...]` | Gráfico de linha |
| `scat x y` | Gráfico de dispersão |
| `help` | Exibe a ajuda rápida |

Nas expressões você pode usar `+ - * / ^`, `log( )`, `exp( )`, `sqrt( )`, `abs( )`, `d( )`, `dlog( )`, defasagens como `x(-1)`, `@trend` e `@seas(k)` (mensal `1..12` ou trimestral `1..4`). Expressões e defasagens são avaliadas sobre a base completa antes do recorte da amostra `smpl`.

## Seus dados e projetos

- **Projetos OpenViews (`.ov`):** salva e reabre a sessão inteira (base de dados, séries criadas com `genr`, amostra ativa `smpl` com validação na leitura, abas de resultados em texto, equações estruturadas, especificações e resultados de painel e histórico de comandos) em um único arquivo ZIP seguro (`data.csv` + `meta.json`). Use **Salvar** na barra de ferramentas (`Ctrl+S` / `Cmd+S`) ou **Abrir** (`Ctrl+O` / `Cmd+O`).
- **Dados tabulares:** CSV (padrão brasileiro ou americano) e Excel, com uma série por coluna e os nomes na primeira linha. Se houver datas, deixe na primeira coluna (`01/03/2024` ou `2024-03-01`). Colunas de texto são preservadas para uso como identificador de unidade (`id`) em painel.
- **Banco Central (SGS):** ao importar pelo código da série (ex.: `433` para IPCA mensal), as séries são juntadas automaticamente pela data.

## Novidades da versão 0.7.1

- **Validação numérica independente:** bases fixas em `tests/validation/dados_validacao.csv` e `tests/validation/painel_validacao.csv`, suíte em NumPy/SciPy (`tests/validation/test_numpy_independente.py`) e comparação condicional com R (`validation/gerar_referencias.R` e `tests/validation/test_referencias_R.py`).

## Novidades da versão 0.7.0

- **Comando `smpl`:** recorte de amostra por data ou posição inteira, exibido na barra de status e no rótulo `Amostra:` da equação, com persistência validada no `.ov` (fallback silencioso para `"all"` se inválido). Expressões e defasagens continuam sendo avaliadas na base completa antes do recorte.
- **Tendência e sazonais em expressões:** suporte seguro no AST de `expr.py` a `@trend` e `@seas(k)` (mensal e trimestral), tanto em `genr` quanto direto em `ls`.
- **MQO ponderado (WLS):** opção `--wls w` em `ls` com validação de pesos estritamente positivos, bloqueio de combinação com `--white`/`--nw`, indicação do método no resultado e aviso explícito de que os diagnósticos usam os resíduos ponderados.

## Novidades da versão 0.6.3

- Correção de compatibilidade no Windows: `benchmark_openviews.py` agora usa `psutil` como alternativa quando `resource` não está disponível.
- Proteção contra arquivos `.ov` excessivamente grandes ou bombas de zip em `project.load_project` (`MAX_CSV_BYTES`, `MAX_META_BYTES`, checagem de razão de compressão e leitura limitada por `LimitedReader`).
- Remoção do código morto `openviews/models.py`.
- Adição de `pytest.ini` filtrando apenas o `DeprecationWarning` conhecido do `statsmodels` sobre `numpy.require`.

## Novidades da 0.6.2

- **Otimização de desempenho e memória:** modo compacto automático para `EquationResult` em bases com `>= 50.000` observações, omitindo vetores completos (`y`, ajustado, resíduo e matriz `X`) no `meta.json` e reduzindo drasticamente o tamanho do `.ov` e o tempo de leitura/escrita.
- **I/O `.ov` otimizado:** gravação de `data.csv` via arquivo temporário em disco antes de empacotar no ZIP com escrita atômica e JSON compacto (`separators=(",", ":")`), mantendo total segurança (sem `pickle`).
- **Interface não bloqueante:** abertura e salvamento de projetos `.ov` em segundo plano via `QThread`.
- **Benchmark integrado:** adicionado `openviews.benchmark_openviews` para medir tempo e uso de memória em bases de 100k, 1M e 5M de linhas.
  - Em testes no macOS (Apple M2): `engine_run` em **0,0155 s** (100k), **0,1029 s** (1M) e **0,4975 s** (5M); `.ov` em 100k com **5,30 MB** (escrita em 1,38 s e leitura em 0,01 s) e em 1M com **52,98 MB** (leitura em 0,086 s).

## Novidades da 0.6.1

- Atualização do texto de ajuda (`help`) com os detalhes de erros padrão e restrição de constante no `--fd`.
- Ajustes de documentação e versão para publicação da release `0.6.1`.

## Novidades da 0.6.0

- Suporte completo a **Dados em painel** via `linearmodels`: `PooledOLS`, `PanelOLS` (entidade, tempo e two-way), `RandomEffects` e `FirstDifferenceOLS` (com mensagem em português orientando a remoção da constante `c` em `--fd`).
- Erros padrão robustos e clusterizados (`unadjusted`, `robust`, `cluster_entity`, `cluster_time`, `cluster_both`), `panelset` com verificação de balanceamento e duplicatas e **Teste de Hausman**.
- Preservação de colunas de texto na importação de CSV/Excel para identificadores de painel (ex.: nomes de municípios) e persistência completa de `panel_spec` e `PanelResult` no arquivo `.ov`.
- Aba de painel (`PanelWidget`) com **Saída**, **Teste de Hausman** e **Copiar Tabela** (Texto, TSV e LaTeX).

## Novidades da 0.5.0

- Objeto estruturado de equação (`EquationResult`) com saída formatada no padrão EViews (coeficientes, erros padrão, estatística t, p-valor, estrelas de significância, R², R² ajustado, SQR, estatística F, Durbin-Watson e critérios AIC, Schwarz e Hannan-Quinn divididos pelo número de observações).
- Menu **Diagnósticos** integrado na aba da equação: Breusch-Godfrey (LM), Breusch-Pagan, White (com termos cruzados), ARCH-LM, Jarque-Bera (com histograma), VIF, RESET de Ramsey, Chow (quebra estrutural), CUSUM e CUSUMSQ sobre resíduos recursivos com bandas de 5%.
- Avaliação de **Previsão** (RMSE, MAE, MAPE e Theil), gráfico **Real / Ajustado / Resíduo**, botão **Copiar Tabela** e **Teste de Wald** para restrições lineares simples (ex.: `x = 0` ou `x = 1, z = 0`).
- Serialização completa das equações no arquivo `.ov` (retrocompatível com projetos da 0.4.0).

## Novidades da 0.4.0

- Projetos `.ov` (estilo workfile do EViews): salva e reabre em um único arquivo a base de dados, séries criadas com `genr`, abas de resultados em texto e histórico de comandos.
- Formato seguro baseado em ZIP com `data.csv` e `meta.json` (UTF-8), sem uso de `pickle`.
- Escrita atômica ao salvar (grava em arquivo temporário no mesmo diretório e só então substitui o arquivo final).
- Indicador de alterações não salvas (`*` no título da janela) e confirmação ao fechar ou abrir outro projeto com mudanças pendentes.
- Botão **Salvar** na barra de ferramentas e abertura unificada de `.ov`, CSV e Excel pelo botão **Abrir** (`Ctrl+O` / `Cmd+O`), mantendo o menu nativo na barra superior do macOS.

## O que ainda não tem

- Abrir arquivos `.wf1` do EViews

## Validação

| Item validado | Contra o quê | Tolerância |
| :--- | :--- | :--- |
| MQO (coef., EP, t, R², R² aj., SQR, DW) | NumPy matricial (`test_numpy_independente.py`) e R `lm` | `1e-8` (NumPy) / `1e-6` (R) |
| White HC1 (`--white`) | NumPy matricial e R `sandwich::vcovHC(..., type="HC1")` | `1e-8` / `1e-6` |
| Newey-West (`--nw`) | NumPy Bartlett (`L = floor(4*(n/100)^(2/9))`); R com tolerância documentada | `1e-8` / `5e-2` |
| WLS (`--wls`) | NumPy ponderado e R `lm(..., weights=w)` | `1e-8` / `1e-6` |
| AIC, BIC (Schwarz), HQIC | Fórmula EViews (divididos por `n`) | `1e-8` |
| Painel FE within + cluster | NumPy within e R `plm::vcovHC` | `1e-8` (within) / `5e-2` (R) |
| Hausman | Qui-quadrado/p-valor em SciPy e R `plm::phtest` | `1e-4` (texto) / `1e-6` (R) |
| ADF (1 defasagem, constante) | `statsmodels.adfuller` vs. NumPy e R `urca::ur.df` | `1e-8` / `1e-6` |

Para gerar as referências em R (requer `sandwich`, `lmtest`, `plm` e `urca`):

```bash
Rscript validation/gerar_referencias.R
```

## Testes e Benchmark

```bash
pip install pytest
python -m pytest
```

Com `uv`:

```bash
uv run python -m pytest -q
```

Para rodar o benchmark de desempenho (100k, 1M e 5M de linhas):

```bash
~/.local/bin/uv run --python 3.12 --with-requirements requirements.txt python -m openviews.benchmark_openviews --max-ov-rows 1000000 --output bench_v070.json
```

## Licença

Distribuído sob a licença **GPL-3.0**. Veja o arquivo `LICENSE` para mais detalhes.
