"""
Etapa 3 — Construção de Vetores Moleculares para Machine Learning (Morgan Fingerprints)

Converte os SMILES padronizados do dataset curado em vetores numéricos binários
(Morgan Fingerprints de raio 2 e 2048 bits), gerando a matriz de atributos X e o
vetor alvo y prontos para treinamento de modelos de Machine Learning (scikit-learn,
XGBoost, PyTorch, etc.), salvando o resultado em formato comprimido (.npz).


"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

DIRETORIO_PROJETO = Path(__file__).resolve().parent
CAMINHO_CSV_CURADO_PADRAO = DIRETORIO_PROJETO / "output" / "moleculas_curadas.csv"
CAMINHO_NPZ_PADRAO = DIRETORIO_PROJETO / "output" / "descritores_morgan_ml.npz"


def construir_matriz_descritores(
    caminho_csv_curado: Path | str,
    tamanho_fingerprint: int = 2048,
    raio_morgan: int = 2,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Gera a matriz de Morgan Fingerprints (X), o vetor alvo (y) e os SMILES válidos.

    Parâmetros:
        caminho_csv_curado: CSV curado com colunas 'smiles_padronizado' e 'composto_ativo'.
        tamanho_fingerprint: Tamanho do vetor binário em bits (padrão: 2048).
        raio_morgan: Raio da vizinhança atômica em ligações químicas (padrão: 2).

    Retorna:
        Tupla (X, y, smiles), onde X tem shape (n_amostras, tamanho_fingerprint)
        e y tem shape (n_amostras,).
    """
    dataset_curado = pd.read_csv(caminho_csv_curado)
    col_smiles = (
        "smiles_padronizado"
        if "smiles_padronizado" in dataset_curado.columns
        else "smiles"
    )

    # Raio 2 considera vizinhanças atômicas de até 2 ligações químicas:
    # - raio 0: verifica átomos isolados (ex.: presença de nitrogênio);
    # - raio 1: verifica vizinhos diretos (ex.: nitrogênio ligado a carbono);
    # - raio 2: verifica até 2 ligações (ex.: nitrogênio-carbono-oxigênio).
    # O fpSize (2048 bits) define o espaço de mapeamento: vetores maiores reduzem
    # colisões entre subestruturas diferentes, porém aumentam a esparsidade (mais zeros).
    gerador_morgan = rdFingerprintGenerator.GetMorganGenerator(
        radius=raio_morgan, fpSize=tamanho_fingerprint
    )

    lista_vetores_binarios: list[np.ndarray] = []
    lista_rotulos_alvo: list[int] = []
    lista_smiles_validos: list[str] = []

    for smiles_limpo, composto_ativo in zip(
        dataset_curado[col_smiles], dataset_curado["composto_ativo"]
    ):
        smiles_str = str(smiles_limpo)
        molecula = Chem.MolFromSmiles(smiles_str)
        if molecula is None:
            continue

        fingerprint_rdkit = gerador_morgan.GetFingerprint(molecula)
        vetor_numpy = np.zeros((tamanho_fingerprint,), dtype=np.uint8)
        DataStructs.ConvertToNumpyArray(fingerprint_rdkit, vetor_numpy)

        lista_vetores_binarios.append(vetor_numpy)
        lista_rotulos_alvo.append(int(composto_ativo))
        lista_smiles_validos.append(smiles_str)

    matriz_features_x = np.vstack(lista_vetores_binarios)
    vetor_gabarito_y = np.array(lista_rotulos_alvo, dtype=np.int32)
    array_smiles = np.array(lista_smiles_validos)

    return matriz_features_x, vetor_gabarito_y, array_smiles


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Gera e salva vetores Morgan Fingerprints (X, y) prontos para Machine Learning."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=CAMINHO_CSV_CURADO_PADRAO,
        help="Caminho do CSV curado (padrão: output/moleculas_curadas.csv).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=CAMINHO_NPZ_PADRAO,
        help="Caminho do arquivo .npz de saída (padrão: output/descritores_morgan_ml.npz).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=2048,
        help="Tamanho do fingerprint em bits (padrão: 2048).",
    )
    parser.add_argument(
        "--raio",
        type=int,
        default=2,
        help="Raio da vizinhança atômica do Morgan Fingerprint (padrão: 2).",
    )
    args = parser.parse_args()

    X, y, smiles = construir_matriz_descritores(
        args.entrada, tamanho_fingerprint=args.bits, raio_morgan=args.raio
    )
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(args.saida, X=X, y=y, smiles=smiles)

    print(
        f"Vetores ML gerados: X={X.shape}, y={y.shape} | "
        f"Ativos: {y.mean() * 100:.1f}% | Salvo em: {args.saida}"
    )
