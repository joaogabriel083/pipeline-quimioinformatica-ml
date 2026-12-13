"""
Pipeline Completo — Curadoria Molecular, Avaliação de Absorção Oral (Lipinski)
e Geração de Vetores para Machine Learning

Executa as 3 etapas em sequência a partir de um CSV bruto de moléculas:
  1. Sanitização, padronização e deduplicação das estruturas químicas.
  2. Avaliação de absorção oral no corpo humano pela Regra dos 5 de Lipinski.
  3. Geração da matriz de Morgan Fingerprints (X) e vetor alvo (y) prontos para ML.
"""

import argparse
import importlib
from pathlib import Path

import numpy as np

etapa1 = importlib.import_module("01_sanitizacao_banco_quimico")
etapa2 = importlib.import_module("02_avaliacao_perfil_lipinski")
etapa3 = importlib.import_module("03_matriz_descritores_morgan")

DIRETORIO_PROJETO = Path(__file__).resolve().parent
CAMINHO_ENTRADA_PADRAO = (
    DIRETORIO_PROJETO / "dados" / "leishmania_major_chembl612879_raw.csv"
)
PASTA_OUTPUT_PADRAO = DIRETORIO_PROJETO / "output"


def executar_pipeline(
    caminho_entrada: Path,
    pasta_saida: Path,
    limiar_nm: float = 10000.0,
    bits: int = 2048,
    raio: int = 2,
) -> None:
    """Executa o fluxo completo de ponta a ponta e salva todos os artefatos em pasta_saida."""
    pasta_saida.mkdir(parents=True, exist_ok=True)

    caminho_curado = pasta_saida / "moleculas_curadas.csv"
    caminho_lipinski = pasta_saida / "perfil_absorcao_lipinski.csv"
    caminho_npz = pasta_saida / "descritores_morgan_ml.npz"

    print("=" * 72)
    print("  PIPELINE QUIMIOINFORMÁTICA: CURADORIA + LIPINSKI + VETORES ML")
    print("=" * 72)

    # Etapa 1: Limpeza e padronização
    df_curado = etapa1.sanitizar_banco_quimico(
        caminho_entrada, limiar_potencia_nm=limiar_nm
    )
    df_curado.to_csv(caminho_curado, index=False)
    print(
        f"[1/3] Curadoria concluída: {len(df_curado)} moléculas únicas "
        f"({df_curado['composto_ativo'].mean() * 100:.1f}% ativas) -> {caminho_curado.name}"
    )

    # Etapa 2: Regra dos 5 de Lipinski (absorção oral humana)
    df_lipinski = etapa2.avaliar_perfil_farmaceutico(
        caminho_curado, limiar_potencia_nm=limiar_nm
    )
    df_lipinski.to_csv(caminho_lipinski, index=False)
    aprovadas = int(df_lipinski["boa_absorcao_oral"].sum())
    print(
        f"[2/3] Absorção oral (Lipinski <= 1 violação): {aprovadas}/{len(df_lipinski)} "
        f"({df_lipinski['boa_absorcao_oral'].mean() * 100:.1f}% aprovadas) -> {caminho_lipinski.name}"
    )

    # Etapa 3: Vetores Morgan Fingerprints para Machine Learning
    X, y, smiles = etapa3.construir_matriz_descritores(
        caminho_curado, tamanho_fingerprint=bits, raio_morgan=raio
    )
    np.savez_compressed(caminho_npz, X=X, y=y, smiles=smiles)
    print(
        f"[3/3] Vetores ML gerados: X={X.shape}, y={y.shape} -> {caminho_npz.name}"
    )
    print("=" * 72)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Executa o pipeline completo: limpeza molecular, Lipinski e vetores ML."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=CAMINHO_ENTRADA_PADRAO,
        help="CSV bruto de entrada (padrão: dataset de exemplo em dados/).",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=PASTA_OUTPUT_PADRAO,
        help="Pasta onde serão salvos os arquivos gerados (padrão: output/).",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=10000.0,
        help="Limiar de atividade em nM para definir composto ativo (padrão: 10000.0).",
    )
    parser.add_argument(
        "--bits",
        type=int,
        default=2048,
        help="Tamanho do Morgan Fingerprint em bits (padrão: 2048).",
    )
    parser.add_argument(
        "--raio",
        type=int,
        default=2,
        help="Raio do Morgan Fingerprint (padrão: 2).",
    )
    args = parser.parse_args()

    executar_pipeline(
        caminho_entrada=args.entrada,
        pasta_saida=args.saida,
        limiar_nm=args.limiar,
        bits=args.bits,
        raio=args.raio,
    )
