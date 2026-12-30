import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { choquesDaTurma, custo, descrever, disciplinas, horarioReal, mediana, resumir, type Dados } from '../src/calculos.ts';

const dados: Dados = JSON.parse(readFileSync(new URL('../src/dados.json', import.meta.url), 'utf8'));
const linhas = (arquivo: string) => readFileSync(new URL(`../../CSV_dos_dados/${arquivo}`, import.meta.url), 'utf8').trim().split(/\r?\n/).slice(1).map((l) => l.split(','));

test('recalcula o custo das 120 execuções publicadas', () => {
  const publicadas = linhas('piloto_resultados.csv');
  assert.equal(publicadas.length, 120);
  for (const [arm, seed, , C, H, alunos] of publicadas) {
    const e = dados.execucoes.find((x) => x.configuracao === arm && x.semente === Number(seed))!;
    assert.deepEqual(custo(dados, e.horario), { curriculo: Number(C), docente: Number(H), alunos: Number(alunos) }, `${arm} ${seed}`);
    assert.deepEqual([e.curriculo, e.alunos], [Number(C), Number(alunos)]);
  }
});

test('horários e turmas são os da entrega', () => {
  const previsoes = linhas('piloto_turmas_previsoes.csv');
  assert.deepEqual(dados.turmas.map((t) => [t.id, t.observado, t.matriculados]), previsoes.map((p) => [p[0], p[2], Number(p[6])]));
  const posicao = new Map(dados.turmas.map((t, i) => [t.id, i]));
  const horarios = new Map(dados.execucoes.map((e) => [`${e.configuracao} ${e.semente}`, e.horario]));
  const solucoes = linhas('piloto_solucoes.csv');
  assert.equal(solucoes.length, 4800);
  for (const [arm, seed, turma, padrao] of solucoes) assert.equal(horarios.get(`${arm} ${seed}`)![posicao.get(turma)!], padrao);
});

test('horário real tem o custo registrado no piloto', () => {
  const { curriculo, alunos } = custo(dados, horarioReal(dados));
  assert.deepEqual({ curriculo, alunos }, dados.observado);
  assert.deepEqual([curriculo, alunos], [160, 42]);
});

test('medianas são as da Tabela V', () => {
  const tabela = { estatico: [98, 188.5], heuristico: [98, 206], reforco_uniforme: [120, 77], pg_pssr_ridge: [120, 77] };
  for (const [c, [curriculo, alunos]] of Object.entries(tabela)) {
    assert.equal(resumir(dados, c, 'curriculo').mediana, curriculo);
    assert.equal(resumir(dados, c, 'alunos').mediana, alunos);
  }
});

test('choques por turma somam o mesmo que o horário inteiro', () => {
  for (const horario of [horarioReal(dados), dados.execucoes[100].horario]) {
    const dentro = dados.turmas.flatMap((_, i) => choquesDaTurma(dados, horario, i)).reduce((s, c) => s + c.alunos, 0) / 2;
    const fora = dados.turmas.reduce((s, t, i) => s + t.opcoes[horario[i]][2], 0);
    assert.equal(dentro + fora, custo(dados, horario).alunos);
  }
});

test('previsão tem uma linha por disciplina e o erro médio do trabalho', () => {
  const lista = disciplinas(dados);
  assert.equal(lista.length, 32);
  const erro = lista.reduce((s, d) => s + Math.abs(d.erro), 0) / lista.length;
  assert.ok(Math.abs(erro - 11.7888) < 0.05, String(erro));
});

test('métodos batem com os arquivos da Etapa 1', () => {
  const { blocos, erroMediano, grupos } = dados.metodos;
  assert.deepEqual(blocos.map((b) => b.n), [3660, 1721, 1939, 1928, 1732]);
  const erros: Record<string, number[]> = {};
  for (const l of linhas('dados_etapa1_resultados.csv')) (erros[l[5]] ??= []).push(Number(l[6]));
  assert.equal(Object.keys(erros).length, 5);
  for (const [m, v] of Object.entries(erros)) {
    assert.equal(v.length, 3660);
    assert.ok(Math.abs(mediana(v) - erroMediano[m]) < 1e-9, m);
  }
  assert.equal(blocos[0].posicoes.random_forest.toFixed(2), '2.63');
  assert.deepEqual([grupos.zigue_zague.n, grupos.zigue_zague.venceu, grupos.demais.venceu], [1005, 65.373, 44.482]);
});

test('descreve o horário em texto', () => {
  assert.equal(descrever([29, 30, 31]), 'Ter N1 a N3');
  assert.equal(descrever([5, 6, 17]), 'Seg M6, Seg T1, Ter M1');
  assert.equal(descrever([16, 17]), 'Seg N5, Ter M1');
});
