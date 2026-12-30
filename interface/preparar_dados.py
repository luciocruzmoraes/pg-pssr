"""Junta os resultados do piloto e da comparação de métodos em um só arquivo para a tela. Uso, na raiz: python interface/preparar_dados.py

Os nomes das disciplinas vêm do catálogo da UFRN, que não está no repositório; por isso ficam
guardados em nomes.csv e só são buscados de novo com --nomes.
"""
import csv
import json
import statistics
import sys
from pathlib import Path

AQUI = Path(__file__).resolve().parent
RAIZ = AQUI.parent
PILOTO = RAIZ / "output" / "ensaio_pg_pssr" / "dados_ufrn"
ENTREGA = RAIZ / "CSV_dos_dados"
POSICOES = RAIZ / "GeneticAlgorithmsSchedullingProblem-main" / "data_ufrn" / "resultados_53" / "ranks_mae.csv"
CATALOGO = RAIZ / "GeneticAlgorithmsSchedullingProblem-main" / "data_ufrn" / "catalogo" / "componentes-curriculares-presenciais.csv"


def ler(arquivo, separador=","):
    csv.field_size_limit(10**8)
    with open(arquivo, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=separador))


def gerar_nomes(componentes):
    linhas = sorted((r["id_componente"], r["codigo"], r["nome"]) for r in ler(CATALOGO, ";") if r["id_componente"] in componentes)
    with open(AQUI / "nomes.csv", "w", encoding="utf-8", newline="") as f:
        escritor = csv.writer(f, lineterminator="\n")
        escritor.writerow(["componente", "codigo", "nome"])
        escritor.writerows(linhas)


def comparar_metodos():
    """Posição média por bloco (Tabela IV do trabalho), mediana do erro e grupos da análise de folga."""
    blocos, erros = {}, {}
    for r in ler(POSICOES):
        bloco = blocos.setdefault(r["bloco"], {"n": int(r["n"]), "diferenca": float(r["nemenyi_cd"]), "posicoes": {}})
        bloco["posicoes"][r["metodo"]] = float(r["rank_medio"])
    for r in ler(ENTREGA / "dados_etapa1_resultados.csv"):
        erros.setdefault(r["metodo"], []).append(float(r["mae"]))
    grupos = {g["grupo"]: {"n": int(g["componentes"]), "venceu": float(g["rf_vence_pct"]), "florestaErro": float(g["mae_medio_rf"]), "ultimoErro": float(g["mae_medio_naive"])}
              for g in ler(ENTREGA / "analise_folga_grupos.csv") if g["recorte"] == "completo"}
    return {"blocos": list(blocos.values()), "erroMediano": {m: statistics.median(v) for m, v in erros.items()}, "grupos": grupos}


def main():
    linhas = ler(PILOTO / "turmas_previsoes.csv")
    if "--nomes" in sys.argv:
        gerar_nomes({t["component"] for t in linhas})
    nomes = {n["componente"]: n for n in ler(AQUI / "nomes.csv")}

    opcoes = {}
    for d in ler(PILOTO / "dominios.csv"):
        # Choques com as turmas de fora do recorte, que não mudam de horário.
        opcoes.setdefault(d["turma"], {})[d["pattern"]] = [int(float(d[c + "_boundary"])) for c in "CHG"]

    turmas = [{
        "id": t["turma"],
        "codigo": nomes[t["component"]]["codigo"],
        "nome": nomes[t["component"]]["nome"],
        "previsto": round(float(t["predicted"]), 1),
        "matriculados": int(float(t["actual_enrollment"])),
        "observado": t["observed_pattern"],
        "opcoes": opcoes[t["turma"]],
    } for t in linhas]
    posicao = {t["id"]: i for i, t in enumerate(turmas)}

    horarios = {}
    for s in ler(PILOTO / "solucoes.csv"):
        horarios.setdefault((s["arm"], s["seed"]), {})[s["turma"]] = s["pattern"]

    usados = {p for t in turmas for p in t["opcoes"]}
    dados = {
        "turmas": turmas,
        "padroes": {p["pattern"]: [int(x) for x in p["slots"].split("|")] for p in ler(PILOTO / "padroes.csv") if p["pattern"] in usados},
        "arestas": [[a["kind"], posicao[a["turma_a"]], posicao[a["turma_b"]], int(float(a["weight"]))] for a in ler(PILOTO / "arestas_internas.csv")],
        "execucoes": [{
            "configuracao": r["arm"],
            "semente": int(r["seed"]),
            "curriculo": int(float(r["C_p"])),
            "alunos": int(float(r["coenroll_pairs"])),
            "horario": [horarios[r["arm"], r["seed"]][t["id"]] for t in turmas],
        } for r in ler(PILOTO / "resultados.csv")],
        "observado": dict(zip(("curriculo", "alunos"), json.loads((PILOTO / "manifesto.json").read_text(encoding="utf-8"))["original_scores"][2:])),
        "metodos": comparar_metodos(),
    }
    with open(AQUI / "src" / "dados.json", "w", encoding="utf-8", newline="\n") as f:
        json.dump(dados, f, ensure_ascii=False, separators=(",", ":"))
    print(len(turmas), "turmas,", len(dados["execucoes"]), "execuções")


if __name__ == "__main__":
    main()
