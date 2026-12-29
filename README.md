# NIDS_CICIDS2017_SBRC_2027

Projeto de detecção de intrusão em redes com dados CIC-IDS2017. O repositório reúne um pipeline de treinamento, componentes de análise de flows, regras de detecção, fusão de sinais e um dashboard.

## Arquitetura

```mermaid
flowchart LR
    A[Pacotes / PCAP] --> B[Extração de flows]
    B --> C[Alinhamento e normalização]
    C --> D[Modelos supervisionados]
    C --> E[Modelos de anomalia]
    B --> F[Regras de detecção]
    D --> G[Fusion Engine]
    E --> G
    F --> G
    G --> H[Dashboard e alertas]
```

`feature_extractor/` calcula atributos de flows, `data_pipeline/` carrega e alinha os dados, e `fusion_engine/` combina as contribuições dos detectores e as regras.

## Modelos disponíveis

| Grupo | Modelos | Finalidade |
|---|---|---|
| Supervisionado | CNN 1D residual, LSTM, Transformer | Ataques conhecidos em dados tabulares |
| Supervisionado | XGBoost, LightGBM | Gradient Boosting eficiente para flows |
| Anomalia | Autoencoder, VAE | Erro de reconstrução e sinais de zero-day |
| Anomalia | Isolation Forest | Outliers aprendidos com tráfego benigno |
| Determinístico | `RuleEngine` | SYN/Xmas scan, DoS e assinaturas web |

As arquiteturas e artefatos são descritos em
[`models/architectures.py`](models/architectures.py) por meio do
`MODEL_REGISTRY`, que permite incluir novos modelos sem espalhar nomes de
arquivos pelo pipeline.

## Instalação

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Dados

O benchmark local fica em `dataset/CIC-IDS2017/`. O diretório contém arquivos Parquet do CIC-IDS2017. O notebook do experimento e o treinamento local usam esse conjunto de dados.

## Notebook do experimento

O experimento está em [`NIDS_CICIDS2017_SBRC_2027.ipynb`](NIDS_CICIDS2017_SBRC_2027.ipynb). É o ponto de entrada do experimento, ele carrega o código e os dados do projeto, treina e avalia os modelos e grava os resultados em `models/`, `artifacts/` e `reports/`. 

### No Google Colab

Abra o notebook no Colab e execute as células em ordem. A primeira célula clona o repositório e muda para a pasta do projeto em `/content/`. As células seguintes localizam o código e o dataset em `dataset/CIC-IDS2017/` e instalam as dependências ausentes quando necessário. O Colab precisa ter acesso à internet para clonar o repositório e instalar pacotes.

### Na máquina local

Abra o notebook a partir deste repositório, com o ambiente Python configurado conforme a seção de instalação. A primeira célula contém comandos específicos do Colab (`/content`); pule essa célula ao executar localmente. A partir da célula seguinte, o notebook encontra a raiz do projeto e usa os arquivos locais, inclusive `dataset/CIC-IDS2017/`.

O treinamento completo pode levar tempo e consumir bastante memória, pois usa os arquivos do dataset e treina vários modelos. Para uma execução reduzida, altere `MODO_RAPIDO = True` na seção de parâmetros do notebook.

Para conferir o formato e a sintaxe das células sem executar o treinamento:

```powershell
python test_notebook_execution.py
```

## Diretório `models/`

Este diretório contém código de arquitetura e treinamento, notebooks auxiliares e o limiar salvo para o autoencoder:

```text
models/
├── architectures.py             # registro e construtores dos modelos
├── retrain_pipeline.py          # pipeline de retreinamento
├── train_local.py               # treinamento local do pipeline
├── train_supervised_dl.ipynb    # notebook de treinamento supervisionado
└── autoencoder/
    ├── threshold.txt            # limiar salvo do autoencoder
    └── train_autoencoder.ipynb  # notebook de treinamento do autoencoder
```

Para iniciar o treinamento local:

```powershell
python models\train_local.py
```

## Detector e dashboard

O dashboard Streamlit é uma interface operacional separada do experimento do notebook. Ele exibe os alertas do detector em tempo real e permite registrar feedback. O detector grava os alertas em `dashboard/alerts.json`, por isso essa pasta também é usada pelo fluxo de detecção. O dashboard não é necessário para executar o experimento offline no notebook.

Para iniciar o detector:

```powershell
python realtime_detector\detector.py
```

Para abrir o dashboard:

```powershell
streamlit run dashboard\app.py
```

## Estrutura do projeto

```text
dashboard/            aplicação Streamlit
data_pipeline/        carregamento e alinhamento de dados
dataset/CIC-IDS2017/  arquivos do benchmark CIC-IDS2017
feature_extractor/    extração de atributos de flows
fusion_engine/        fusão de sinais, regras e feedback
models/               arquiteturas e rotinas de treinamento
realtime_detector/    detecção em tempo real
```
