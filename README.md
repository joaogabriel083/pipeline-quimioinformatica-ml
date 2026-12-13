# Pipeline de Quimioinformática — Curadoria Molecular, Absorção Oral (Lipinski) e Vetores para Machine Learning

Pipeline genérico em Python (**RDKit**, **Pandas** e **NumPy**) para **limpar, padronizar e deduplicar** bancos de dados moleculares, identificar **quais moléculas têm boa probabilidade de absorção oral no corpo humano (Regra dos 5 de Lipinski)** e exportar **vetores numéricos prontos para Machine Learning** (Morgan Fingerprints `X` e rótulos `y`).

> O arquivo `dados/leishmania_major_chembl612879_raw.csv` incluído no repositório serve apenas como **dataset de exemplo** (bioensaios reais do ChEMBL); todo o pipeline foi projetado para funcionar com **qualquer** banco molecular em CSV.

## Estrutura do Projeto

```text
01-pipeline-quimioinformatica-ml/
├── dados/
│   └── leishmania_major_chembl612879_raw.csv   # [Exemplo de entrada] CSV bruto estilo ChEMBL
├── output/
│   ├── moleculas_curadas.csv                   # [Saída] Estruturas padronizadas e únicas
│   ├── perfil_absorcao_lipinski.csv            # [Saída] Propriedades + flag boa_absorcao_oral
│   └── descritores_morgan_ml.npz               # [Saída] Matriz X e vetor y prontos para ML
├── 01_sanitizacao_banco_quimico.py             # Etapa 1: limpeza, padronização e deduplicação
├── 02_avaliacao_perfil_lipinski.py             # Etapa 2: Regra dos 5 de Lipinski (absorção oral)
├── 03_matriz_descritores_morgan.py             # Etapa 3: Morgan Fingerprints (X, y) em .npz
├── pipeline_completo.py                        # Executa as 3 etapas em um único comando
├── requirements.txt
└── README.md
```

## O que o pipeline faz

1. **Limpeza e padronização (`01_sanitizacao_banco_quimico.py` — *original: `teste2.py`*)**
   - Filtra registros válidos, remove sais e solventes (`LargestFragmentChooser`), descarta compostos puramente inorgânicos, neutraliza cargas e canoniza tautômeros.
   - Gera `InChIKey` e SMILES canônico, eliminando duplicatas e registros com conflito experimental de atividade.

2. **Avaliação de absorção oral humana (`02_avaliacao_perfil_lipinski.py` — *original: `teste1.py`*)**
   - Calcula Massa Molecular, `LogP`, doadores (`HBD`) e aceptores (`HBA`) de ligação de hidrogênio.
   - Aplica a **Regra dos 5 de Lipinski** e gera a coluna `boa_absorcao_oral` (`1` para moléculas com até 1 violação, indicando bom potencial de absorção oral no corpo humano).

3. **Vetores prontos para Machine Learning (`03_matriz_descritores_morgan.py` — *original: `teste3.py`*)**
   - Converte cada SMILES padronizado em um vetor binário **Morgan Fingerprint** (padrão: raio 2, 2048 bits).
   - Salva `X` (atributos), `y` (atividade biológica) e `smiles` em `output/descritores_morgan_ml.npz`.

## Como executar (pipeline completo)

```bash
pip install -r requirements.txt
python pipeline_completo.py
```

Para carregar os vetores gerados em qualquer projeto de Machine Learning (scikit-learn, XGBoost, PyTorch):

```python
import numpy as np

dados = np.load("output/descritores_morgan_ml.npz")
X, y = dados["X"], dados["y"]
```

## Como replicar com seus próprios dados

Você pode apontar qualquer CSV de entrada (e customizar colunas, limiar de atividade e tamanho do fingerprint):

```bash
# Pipeline completo com outro dataset
python pipeline_completo.py --entrada caminho/meus_compostos.csv --saida output/ --limiar 5000 --bits 1024 --raio 2

# Ou executar etapas individuais com colunas customizadas:
python 01_sanitizacao_banco_quimico.py --entrada meus_dados.csv --col-smiles SMILES --col-valor IC50_nM --limiar 1000
python 02_avaliacao_perfil_lipinski.py --entrada output/moleculas_curadas.csv
python 03_matriz_descritores_morgan.py --entrada output/moleculas_curadas.csv --bits 2048 --raio 2
```
