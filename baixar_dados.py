"""Baixa do portal dados.ufrn.br os mesmos arquivos de dados usados nos experimentos.

Uso (na raiz deste pacote):
    python baixar_dados.py            # baixa só o que falta
    python baixar_dados.py --conferir # só confere os arquivos presentes contra SHA256SUMS.txt

Os arquivos são gravados exatamente nos caminhos que o código espera
(GeneticAlgorithmsSchedullingProblem-main/data_ufrn/...). As URLs são resolvidas
pela API CKAN do portal, pelo NOME do recurso e não pelo nome do arquivo, como faz
demanda/coleta.py.

Atenção: o portal é atualizado pela UFRN. Um arquivo baixado hoje pode diferir do
usado em 2026; o script avisa quando o SHA-256 não confere. Os arquivos que vêm no
.zip são os usados de fato nos experimentos.

As séries agregadas (data_ufrn/demanda/demanda-AAAA.S.csv, 40 períodos) não são
baixadas prontas: são geradas por demanda.coleta, que baixa turmas e matrículas de
cada período (~70 MB por período), agrega e apaga o bruto. Este script chama a coleta
no fim, com os mesmos parâmetros da rodada (2007.1 a 2025.2).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
REPO = RAIZ / 'GeneticAlgorithmsSchedullingProblem-main'
DADOS = REPO / 'data_ufrn'
CKAN = 'https://dados.ufrn.br/api/3/action/package_show?id={}'

# destino -> (pacote CKAN, padrão do nome do recurso)
ARQUIVOS = {
    'bruto/turmas-2019.2.csv': ('turmas', r'Turmas de 2019\.2$'),
    'bruto/matricula-componente-20192.csv': ('matriculas-componentes', r'Matrículas de 2019\.2$'),
    'bruto/curriculo-componente-graduacao.csv': ('curriculo-componente', r'Currículo Componente - Graduação'),
    'bruto/componentes-curriculares-presenciais.csv': ('componentes-curriculares', r'Componentes Curriculares Presenciais'),
    'bruto/estruturas-curriculares.csv': ('estruturas-curriculares', r'^Estruturas Curriculares$'),
    'bruto/cursos-de-graduacao.csv': ('cursos-de-graduacao', r'Cursos'),
    'bruto/docentes.csv': ('docentes', r'Docentes'),
    'catalogo/componentes-curriculares-presenciais.csv': ('componentes-curriculares', r'Componentes Curriculares Presenciais'),
    'catalogo/componentes-curriculares-semi-presenciais.csv': ('componentes-curriculares', r'Semi-Presenciais'),
    'catalogo/componentes-curriculares-ead.csv': ('componentes-curriculares', r'de EAD'),
}
for sem in ('2020.2', '2021.2', '2022.2', '2023.2', '2024.2', '2025.1', '2025.2'):  # usados pelo simulador, não pelos experimentos
    ARQUIVOS[f'bruto/turmas-{sem}.csv'] = ('turmas', rf'Turmas de {re.escape(sem)}$')


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for bloco in iter(lambda: f.read(1 << 20), b''):
            h.update(bloco)
    return h.hexdigest()


def esperados() -> dict:
    out = {}
    for linha in (RAIZ / 'SHA256SUMS.txt').read_text(encoding='utf-8').splitlines():
        if linha.strip():
            h, caminho = linha.split(None, 1)
            out[caminho.strip().lstrip('*')] = h
    return out


def curl(url: str, destino: Path) -> None:
    # curl, como em demanda/coleta.py: a cadeia TLS do portal não é aceita pelo
    # repositório de certificados padrão do Python.
    destino.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(['curl', '-sS', '-L', '-o', str(destino), url], check=True)


_cache: dict = {}


def recurso(pacote: str, padrao: str) -> str:
    if pacote not in _cache:
        tmp = DADOS / '_meta' / f'pacote-{pacote}.json'
        curl(CKAN.format(pacote), tmp)
        _cache[pacote] = json.loads(tmp.read_text(encoding='utf-8'))['result']['resources']
    achados = [r['url'] for r in _cache[pacote]
               if r.get('format') == 'CSV' and re.search(padrao, r.get('name', ''))]
    if len(achados) != 1:
        raise SystemExit(f'recurso não encontrado de forma única em {pacote}: {padrao} ({len(achados)})')
    return achados[0]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--conferir', action='store_true', help='só confere SHA-256 dos arquivos presentes')
    ap.add_argument('--sem-coleta', action='store_true', help='não gera as séries agregadas (demanda.coleta)')
    args = ap.parse_args()
    exp = esperados()
    divergentes = 0
    for rel, (pacote, padrao) in ARQUIVOS.items():
        destino = DADOS / rel
        chave = destino.relative_to(RAIZ).as_posix()
        if not destino.exists():
            if args.conferir:
                print(f'ausente      {chave}')
                continue
            print(f'baixando     {chave}')
            curl(recurso(pacote, padrao), destino)
        ok = exp.get(chave) == sha256(destino)
        divergentes += not ok
        print(f"{'confere     ' if ok else 'DIFERE      '} {chave}")
    if not args.conferir and not args.sem_coleta:
        print('\ngerando as séries agregadas com demanda.coleta (demora: ~40 períodos de ~70 MB)...')
        subprocess.run([sys.executable, '-m', 'demanda.coleta', '--since', '2007.1', '--until', '2025.2'],
                       cwd=REPO, check=True)
    if divergentes:
        print(f'\n{divergentes} arquivo(s) diferem da versão usada nos experimentos: o portal foi '
              'atualizado depois. Para reproduzir os números do artigo, use os arquivos do .zip.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
