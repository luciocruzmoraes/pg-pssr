import type { Dados } from './calculos.ts';
import bruto from './dados.json';

export const dados = bruto as unknown as Dados;

/** Mesmas cores da tela da previsão: azul usa a previsão, verde não usa, cinza é a base. */
export const CONFIGURACOES = [
  { id: 'estatico', nome: 'Estático', sobre: 'sem peso extra, começo sorteado', cor: 'var(--neutro)' },
  { id: 'heuristico', nome: 'Heurístico', sobre: 'sem peso extra, começo guiado pelo custo', cor: 'var(--neutro)' },
  { id: 'reforco_uniforme', nome: 'Reforço uniforme', sobre: 'peso extra, sem a previsão', cor: 'var(--verde)' },
  { id: 'pg_pssr_ridge', nome: 'PG-PSSR', sobre: 'peso extra e previsão', cor: 'var(--azul)' },
];

const repetidas = new Map<string, number>();
for (const t of dados.turmas) repetidas.set(t.codigo, (repetidas.get(t.codigo) ?? 0) + 1);
const contagem = new Map<string, number>();
/** Código da disciplina, com letra quando ela tem mais de uma turma no recorte. */
export const ROTULOS = dados.turmas.map((t) => {
  if (repetidas.get(t.codigo) === 1) return t.codigo;
  const n = contagem.get(t.codigo) ?? 0;
  contagem.set(t.codigo, n + 1);
  return `${t.codigo} ${String.fromCharCode(65 + n)}`;
});

export const numero = (v: number) => v.toLocaleString('pt-BR', { maximumFractionDigits: 1 });
