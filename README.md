# OpenViews

Programa de econometria de código aberto (GPL-3). Versão **0.2.0**.

Interface desktop inspirada no EViews, feita em Python com PySide6, Pandas, NumPy, Statsmodels e Matplotlib. Suporta arquivos CSV (padrão brasileiro e americano), Excel (`.xlsx`/`.xlsm`) e importação direta de séries do Banco Central do Brasil (API SGS).

## Como rodar

Precisa do Python 3.10 ou mais novo (https://www.python.org). Na instalação no Windows, marque "Add Python to PATH".

- **Windows:** dê dois cliques em `iniciar_windows.bat`. A primeira vez demora, porque baixa as bibliotecas.
- **Mac:** abra o Terminal, digite `bash ` (com espaço), arraste o arquivo `iniciar_mac.command` para a janela e aperte Enter. No Mac, use Cmd no lugar de Ctrl e o menu Ajuda no lugar de F1.
- **Linux:**
  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python main.py
  ```

## Primeiro teste

Vá em **Arquivo > Carregar dados de exemplo** (dados fictícios) e digite na barra de comandos:

```text
ls consumo c renda juros
ls consumo c renda juros --white
ls consumo c renda juros --nw
adf renda
coint consumo renda juros
arima consumo 1 0 1 12
genr lr = log(renda)
plot consumo renda
```

`help` ou F1 mostra todos os comandos.

## Comandos disponíveis

| Comando | Descrição |
| :--- | :--- |
| `ls y c x1 x2` | Regressão por MQO (`c` = constante) |
| `ls y c x1 x2 --white` | MQO com erros padrão robustos de White (HC1) |
| `ls y c x1 x2 --nw` | MQO com erros padrão Newey-West (HAC) |
| `genr z = expressão` | Cria uma nova série transformada |
| `adf x [n\|c\|ct]` | Teste de raiz unitária de Dickey-Fuller Aumentado |
| `coint y x1 [x2 ...] [c\|ct]` | Teste de cointegração de Engle-Granger |
| `arima y p d q [h]` | Modelo ARIMA(p,d,q) com previsão de `h` passos (padrão: 12) e IC 95% |
| `stats [x y ...]` | Estatísticas descritivas |
| `corr [x y ...]` | Matriz de correlação |
| `plot x [y ...]` | Gráfico de linha |
| `scat x y` | Gráfico de dispersão |
| `help` | Exibe a ajuda rápida |

Nas expressões você pode usar `+ - * / ^`, `log( )`, `exp( )`, `sqrt( )`, `abs( )`, `d( )`, `dlog( )` e defasagens como `x(-1)`.

## Seus dados

CSV (padrão brasileiro ou americano) e Excel, com uma série por coluna e os nomes na primeira linha.
Se houver datas, deixe na primeira coluna (`01/03/2024` ou `2024-03-01`). Colunas de texto são ignoradas.
Ao importar do Banco Central (SGS), as séries são juntadas automaticamente pela data.

## Novidades da v0.2.0

- Teste de cointegração de Engle-Granger (`coint`)
- Erros padrão robustos de White (`--white`) e Newey-West/HAC (`--nw`) no MQO
- Estimação de modelos ARIMA com teste Ljung-Box e previsão com intervalo de confiança de 95% (`arima`)

## O que ainda não tem

- Abrir arquivos `.wf1` do EViews
- Gráfico da previsão do ARIMA com banda de confiança
- VAR e dados em painel
- Correlograma (ACF/PACF)
- Salvar o projeto inteiro (dá para salvar os dados e cada resultado separadamente)

## Testes

```bash
pip install pytest
python -m pytest
```

## Licença

Distribuído sob a licença **GPL-3.0**. Veja o arquivo `LICENSE` para mais detalhes.
