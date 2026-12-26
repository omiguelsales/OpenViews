# OpenViews

Programa de econometria de código aberto (GPL-3). Versão 0.1.

## Como rodar

Precisa do Python 3.10 ou mais novo (https://www.python.org). Na instalação no Windows, marque "Add Python to PATH".

- Windows: dê dois cliques em `iniciar_windows.bat`. A primeira vez demora, porque baixa as bibliotecas.
- Mac: abra o Terminal, digite `bash ` (com espaço), arraste o arquivo `iniciar_mac.command` para a janela e aperte Enter. No Mac, use Cmd no lugar de Ctrl e o menu Ajuda no lugar de F1.
- Linux: `python3 -m venv .venv && .venv/bin/pip install -r requirements.txt && .venv/bin/python main.py`

## Primeiro teste

Arquivo > Carregar dados de exemplo (dados fictícios) e digite na barra de comandos:

    ls consumo c renda juros
    adf renda
    genr lr = log(renda)
    plot consumo renda

`help` ou F1 mostra todos os comandos.

## Seus dados

CSV (padrão brasileiro ou americano) e Excel, com uma série por coluna e os nomes na primeira linha.
Se houver datas, deixe na primeira coluna (01/03/2024 ou 2024-03-01). Colunas de texto são ignoradas.
Ao importar do Banco Central, as séries são juntadas pela data.

## O que ainda não tem

- Abrir arquivos .wf1 do EViews
- ARIMA, VAR, cointegração, painel
- Erros padrão robustos
- Salvar o projeto inteiro (dá para salvar os dados e cada resultado)

## Testes

    pip install pytest
    python -m pytest
