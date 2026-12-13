"""
Etapa 2 — Avaliação de Absorção Oral no Corpo Humano (Regra dos 5 de Lipinski)

Calcula descritores físico-químicos fundamentais (Massa Molecular, LogP, doadores
e aceptores de ligação de hidrogênio) e aplica a Regra dos 5 de Lipinski para
identificar quais moléculas têm maior probabilidade de serem bem absorvidas por
via oral no organismo humano (<= 1 violação às regras).

Funciona tanto sobre o dataset já curado (output/moleculas_curadas.csv) quanto
diretamente sobre um CSV bruto do ChEMBL (calculando também o pIC50).


"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, Lipinski

RDLogger.DisableLog("rdApp.*")

DIRETORIO_PROJETO = Path(__file__).resolve().parent
CAMINHO_CSV_CURADO_PADRAO = DIRETORIO_PROJETO / "output" / "moleculas_curadas.csv"
CAMINHO_CSV_BRUTO_PADRAO = (
    DIRETORIO_PROJETO / "dados" / "leishmania_major_chembl612879_raw.csv"
)
CAMINHO_CSV_LIPINSKI_PADRAO = (
    DIRETORIO_PROJETO / "output" / "perfil_absorcao_lipinski.csv"
)


def avaliar_perfil_farmaceutico(
    caminho_csv: Path | str, limiar_potencia_nm: float = 10000.0
) -> pd.DataFrame:
    """
    Avalia o perfil de absorção oral (Regra dos 5 de Lipinski) das moléculas.

    Aceita dois formatos de entrada:
      1. CSV curado (contendo 'smiles_padronizado' e opcionalmente 'inchikey'/'composto_ativo').
      2. CSV bruto do ChEMBL (contendo 'canonical_smiles', 'standard_units' e 'standard_value').

    Retorna:
        DataFrame com propriedades físico-químicas, contagem de violações e
        a coluna booleana/inteira 'boa_absorcao_oral' (1 se <= 1 violação).
    """
    dados = pd.read_csv(caminho_csv)
    modo_curado = "smiles_padronizado" in dados.columns

    if modo_curado:
        registros = dados.copy()
        col_smiles = "smiles_padronizado"
    else:
        dados["standard_value"] = pd.to_numeric(
            dados["standard_value"], errors="coerce"
        )
        registros = dados[
            dados["canonical_smiles"].notna()
            & (dados["standard_units"] == "nM")
            & (dados["standard_value"] > 0)
        ].copy()
        col_smiles = "canonical_smiles"
        # Invertemos a escala (pIC50 = 9 - log10(IC50_nM)) para identificar mais facilmente
        # as moléculas que precisam de menor concentração para exercer atividade biológica.
        registros["potencia_pic50"] = 9.0 - np.log10(registros["standard_value"])
        registros["composto_ativo"] = (
            registros["standard_value"] <= limiar_potencia_nm
        ).astype(int)

    diagnostico_moleculas: list[dict[str, str | float | int]] = []

    for _, linha in registros.iterrows():
        smiles = str(linha[col_smiles])
        estrutura_mol = Chem.MolFromSmiles(smiles)
        if estrutura_mol is None:
            continue

        peso_molecular = Descriptors.MolWt(estrutura_mol)
        lipofilicidade_logp = Descriptors.MolLogP(estrutura_mol)
        doadores_h = Lipinski.NumHDonors(estrutura_mol)
        aceptores_h = Lipinski.NumHAcceptors(estrutura_mol)

        total_violacoes = (
            int(peso_molecular > 500.0)
            + int(lipofilicidade_logp > 5.0)
            + int(doadores_h > 5)
            + int(aceptores_h > 10)
        )
        boa_absorcao = int(total_violacoes <= 1)

        item: dict[str, str | float | int] = {}
        if "inchikey" in registros.columns:
            item["inchikey"] = str(linha["inchikey"])
        item["smiles"] = smiles
        if "potencia_pic50" in registros.columns:
            item["potencia_pic50"] = round(float(linha["potencia_pic50"]), 3)
        if "composto_ativo" in registros.columns:
            item["composto_ativo"] = int(linha["composto_ativo"])

        item.update(
            {
                "peso_molecular": round(peso_molecular, 2),
                "logp": round(lipofilicidade_logp, 2),
                "doadores_h": int(doadores_h),
                "aceptores_h": int(aceptores_h),
                "violacoes_lipinski": total_violacoes,
                "boa_absorcao_oral": boa_absorcao,
            }
        )
        diagnostico_moleculas.append(item)

    return pd.DataFrame(diagnostico_moleculas)


if __name__ == "__main__":
    entrada_padrao = (
        CAMINHO_CSV_CURADO_PADRAO
        if CAMINHO_CSV_CURADO_PADRAO.exists()
        else CAMINHO_CSV_BRUTO_PADRAO
    )

    parser = argparse.ArgumentParser(
        description="Avalia potencial de absorção oral humana (Regra de Lipinski)."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=entrada_padrao,
        help="Caminho do CSV (curado ou bruto) de entrada.",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=CAMINHO_CSV_LIPINSKI_PADRAO,
        help="Caminho do CSV de saída (padrão: output/perfil_absorcao_lipinski.csv).",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=10000.0,
        help="Limiar de atividade em nM (usado apenas se a entrada for CSV bruto).",
    )
    args = parser.parse_args()

    tabela_diagnostico = avaliar_perfil_farmaceutico(
        args.entrada, limiar_potencia_nm=args.limiar
    )
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    tabela_diagnostico.to_csv(args.saida, index=False)

    aprovadas = int(tabela_diagnostico["boa_absorcao_oral"].sum())
    taxa_aprovacao = tabela_diagnostico["boa_absorcao_oral"].mean() * 100
    print(
        f"Total analisado: {len(tabela_diagnostico)} | "
        f"Boa absorção oral (Lipinski <= 1 violação): {aprovadas} ({taxa_aprovacao:.1f}%)"
    )
    print(f"Relatório salvo em: {args.saida}")
    print("\nAmostra dos 10 primeiros registros:")
    print(tabela_diagnostico.head(10).to_string(index=False))
