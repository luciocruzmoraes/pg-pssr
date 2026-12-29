"""Testes da analise de folga. Uso, na raiz: python -m unittest discover -s testes -v"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analise_folga as af


def montar(casos):
    """casos: lista de (mae do naive, mae do Random Forest, acf1)."""
    resultados = pd.DataFrame(
        [{"id_componente": i, "metodo": m, "mae": v}
         for i, (nv, rf, _) in enumerate(casos) for m, v in (("naive", nv), ("random_forest", rf))])
    amostra = pd.DataFrame([{"id_componente": i, "acf1": c[2]} for i, c in enumerate(casos)])
    return af.montar_tabela(resultados, amostra)


class TestFolga(unittest.TestCase):
    def test_folga_e_grupo(self):
        t = montar([(10, 5, -0.3), (10, 12, 0.0)])
        self.assertAlmostEqual(t.loc[0, "folga"], 0.5)
        self.assertAlmostEqual(t.loc[1, "folga"], -0.2)
        self.assertEqual(t["zigue_zague"].tolist(), [True, False])

    def test_limite_de_20_por_cento_entra(self):
        r = af.resumir(montar([(10, 8, 0.1), (10, 8.1, 0.1)]))
        self.assertEqual((r["rf_vence_pct"], r["rf_vence_com_folga_pct"]), (100, 50))

    def test_naive_sem_erro_nao_conta_como_folga(self):
        r = af.resumir(montar([(0, 2, 0.1), (0, 0, 0.1)]))
        self.assertEqual((r["rf_vence_pct"], r["rf_vence_com_folga_pct"]), (0, 0))

    def test_dado_ausente_interrompe(self):
        with self.assertRaises(ValueError):
            montar([(10, 5, float("nan"))])

    def test_sem_extremos_tira_o_maior_ganho(self):
        t = montar([(10, 9, 0.1)] * 99 + [(500, 1, 0.1)])
        self.assertNotIn(99, af.sem_extremos(t).index)
        self.assertEqual(len(af.sem_extremos(t)), 99)


class TestDadosReais(unittest.TestCase):
    def test_grupos_cobrem_todos_os_componentes(self):
        res = pd.read_csv(af.DADOS / "dados_etapa1_resultados.csv", encoding="utf-8-sig")
        amo = pd.read_csv(af.DADOS / "dados_etapa1_amostra.csv", encoding="utf-8-sig")
        r = af.analisar(af.montar_tabela(res, amo)).set_index(["recorte", "grupo"])["componentes"]
        self.assertEqual(r["completo", "todos"], 3660)
        for recorte in ("completo", "sem_extremos"):
            self.assertEqual(r[recorte, "zigue_zague"] + r[recorte, "demais"], r[recorte, "todos"])


if __name__ == "__main__":
    unittest.main()
