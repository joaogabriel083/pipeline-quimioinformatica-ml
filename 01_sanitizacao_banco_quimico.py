"""
Etapa 1 — Sanitização e Padronização de Bancos Moleculares

Lê um arquivo CSV contendo estruturas moleculares (SMILES) e valores de atividade
biológica (ex.: IC50 em nM exportado do ChEMBL), filtra registros válidos, padroniza
as estruturas (remoção de sais/solventes, descarte de compostos inorgânicos,
neutralização de cargas e canonização de tautômeros) e remove duplicatas ou
registros com conflito experimental de atividade.

"""

import argparse
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize

# Silencia avisos internos verbosos do RDKit durante a leitura/padronização
RDLogger.DisableLog("rdApp.*")

DIRETORIO_PROJETO = Path(__file__).resolve().parent
CAMINHO_CSV_BRUTO_PADRAO = (
    DIRETORIO_PROJETO / "dados" / "leishmania_major_chembl612879_raw.csv"
)
CAMINHO_CSV_CURADO_PADRAO = DIRETORIO_PROJETO / "output" / "moleculas_curadas.csv"


def sanitizar_banco_quimico(
    caminho_csv_bruto: Path | str,
    limiar_potencia_nm: float = 10000.0,
    col_smiles: str = "canonical_smiles",
    col_valor: str = "standard_value",
    col_unidade: str = "standard_units",
    unidade_alvo: str = "nM",
) -> pd.DataFrame:
    """
    Limpa, padroniza e deduplica estruturas químicas de um CSV de bioensaios.

    Parâmetros:
        caminho_csv_bruto: Caminho para o CSV bruto.
        limiar_potencia_nm: Limite de concentração para classificar o composto como ativo (1).
        col_smiles: Nome da coluna contendo os SMILES.
        col_valor: Nome da coluna contendo o valor numérico de atividade.
        col_unidade: Nome da coluna contendo a unidade da medida (opcional).
        unidade_alvo: Unidade esperada para filtragem (ex.: 'nM').

    Retorna:
        DataFrame curado com colunas ['inchikey', 'smiles_padronizado', 'composto_ativo'].
    """
    dados_brutos = pd.read_csv(caminho_csv_bruto)
    dados_brutos[col_valor] = pd.to_numeric(dados_brutos[col_valor], errors="coerce")

    mascara_valida = dados_brutos[col_smiles].notna() & (dados_brutos[col_valor] > 0)
    if col_unidade in dados_brutos.columns and unidade_alvo:
        mascara_valida &= dados_brutos[col_unidade] == unidade_alvo

    dados_validos = dados_brutos[mascara_valida]

    # Organiza as moléculas para evitar "análise dupla" de estruturas idênticas,
    # o que gastaria mais tempo e poderia gerar resultados inconsistentes.
    extrator_fragmento_principal = rdMolStandardize.LargestFragmentChooser(
        preferOrganic=True
    )
    neutralizador_cargas = rdMolStandardize.Uncharger()
    padronizador_tautomeros = rdMolStandardize.TautomerEnumerator()

    estruturas_padronizadas: list[dict[str, str | int]] = []

    for smiles_bruto, valor_atividade in zip(
        dados_validos[col_smiles], dados_validos[col_valor]
    ):
        # Converte o SMILES em estrutura química; registros inválidos são descartados
        mol_bruta = Chem.MolFromSmiles(str(smiles_bruto))
        if mol_bruta is None:
            continue

        # Diferentes softwares representam grupos funcionais de formas distintas;
        # normalizamos para evitar imprecisão e duplicidade desnecessária.
        mol_normalizada = rdMolStandardize.Cleanup(mol_bruta)

        # Removemos solventes e sais para obter o composto puro (a molécula em si):
        # se pesarmos um pote metálico com coisas dentro, medimos "coisas + pote",
        # e queremos apenas as "coisas" (as moléculas orgânicas de interesse).
        mol_sem_sal = extrator_fragmento_principal.choose(mol_normalizada)
        possui_carbono = any(
            atomo.GetAtomicNum() == 6 for atomo in mol_sem_sal.GetAtoms()
        )
        if not possui_carbono:
            # Descarta compostos puramente inorgânicos (ex.: sais metálicos)
            continue

        mol_neutra = neutralizador_cargas.uncharge(mol_sem_sal)
        mol_canonica = padronizador_tautomeros.Canonicalize(mol_neutra)

        identificador_inchikey = Chem.MolToInchiKey(mol_canonica)
        smiles_limpo = Chem.MolToSmiles(mol_canonica, isomericSmiles=True)

        estruturas_padronizadas.append(
            {
                "inchikey": identificador_inchikey,
                "smiles_padronizado": smiles_limpo,
                "composto_ativo": int(valor_atividade <= limiar_potencia_nm),
            }
        )

    df_intermediario = pd.DataFrame(estruturas_padronizadas)

    # Remove duplicatas e descarta moléculas com conflito experimental
    # (quando o mesmo InChIKey aparece como ativo e inativo em ensaios diferentes).
    registros_unicos: list[dict[str, str | int]] = []
    for _, grupo_composto in df_intermediario.groupby("inchikey", sort=False):
        if grupo_composto["composto_ativo"].nunique() > 1:
            continue
        registros_unicos.append(grupo_composto.iloc[0].to_dict())

    return pd.DataFrame(registros_unicos)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sanitiza e padroniza estruturas químicas de um CSV de bioensaios."
    )
    parser.add_argument(
        "--entrada",
        type=Path,
        default=CAMINHO_CSV_BRUTO_PADRAO,
        help="Caminho do CSV bruto de entrada.",
    )
    parser.add_argument(
        "--saida",
        type=Path,
        default=CAMINHO_CSV_CURADO_PADRAO,
        help="Caminho do CSV curado de saída (padrão: output/moleculas_curadas.csv).",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=10000.0,
        help="Limiar de atividade em nM para classificar composto como ativo (padrão: 10000.0).",
    )
    parser.add_argument(
        "--col-smiles",
        default="canonical_smiles",
        help="Nome da coluna com SMILES (padrão: canonical_smiles).",
    )
    parser.add_argument(
        "--col-valor",
        default="standard_value",
        help="Nome da coluna com valor de atividade (padrão: standard_value).",
    )
    parser.add_argument(
        "--col-unidade",
        default="standard_units",
        help="Nome da coluna com unidade da medida (padrão: standard_units).",
    )
    args = parser.parse_args()

    df_curado = sanitizar_banco_quimico(
        args.entrada,
        limiar_potencia_nm=args.limiar,
        col_smiles=args.col_smiles,
        col_valor=args.col_valor,
        col_unidade=args.col_unidade,
    )
    args.saida.parent.mkdir(parents=True, exist_ok=True)
    df_curado.to_csv(args.saida, index=False)

    ativos = int(df_curado["composto_ativo"].sum())
    print(f"Sanitização concluída! Arquivo salvo em: {args.saida}")
    print(
        f"Compostos únicos válidos: {len(df_curado)} | "
        f"Ativos (<= {args.limiar:.0f} nM): {ativos} ({df_curado['composto_ativo'].mean() * 100:.1f}%)"
    )
