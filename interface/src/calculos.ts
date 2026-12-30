export type Tipo = 'C' | 'H' | 'G';
export type Turma = {
  id: string; codigo: string; nome: string; previsto: number; matriculados: number; observado: string;
  /** Choques [currículo, docente, alunos] com as turmas de fora do recorte, por horário possível. */
  opcoes: Record<string, number[]>;
};
export type Execucao = { configuracao: string; semente: number; curriculo: number; alunos: number; horario: string[] };
export type Dados = {
  turmas: Turma[];
  padroes: Record<string, number[]>;
  arestas: [Tipo, number, number, number][];
  execucoes: Execucao[];
  observado: { curriculo: number; alunos: number };
  metodos: {
    /** Na ordem: todas, histórico curto, histórico longo, autocorrelação alta e baixa. */
    blocos: { n: number; diferenca: number; posicoes: Record<string, number> }[];
    erroMediano: Record<string, number>;
    grupos: Record<'todos' | 'zigue_zague' | 'demais', { n: number; venceu: number; florestaErro: number; ultimoErro: number }>;
  };
};
export type Choque = { turma: number; curriculo: number; docente: number; alunos: number };

const COLUNA: Record<Tipo, 0 | 1 | 2> = { C: 0, H: 1, G: 2 };
const NOME = ['curriculo', 'docente', 'alunos'] as const;

export const AULAS_POR_DIA = 17;
export const DIAS = ['Seg', 'Ter', 'Qua', 'Qui', 'Sex', 'Sáb'];
/** 6 aulas de manhã, 6 à tarde e 5 à noite, como no sistema da UFRN. */
export const AULAS = Array.from({ length: AULAS_POR_DIA }, (_, i) => (i < 6 ? `M${i + 1}` : i < 12 ? `T${i - 5}` : `N${i - 11}`));

export const horarioReal = (dados: Dados) => dados.turmas.map((t) => t.observado);

function seChocam(dados: Dados, a: string, b: string) {
  return dados.padroes[a].some((aula) => dados.padroes[b].includes(aula));
}

/** Custo do horário inteiro: choques entre as 40 turmas mais os choques com as turmas de fora. */
export function custo(dados: Dados, horario: string[]) {
  const total = [0, 0, 0];
  dados.turmas.forEach((t, i) => t.opcoes[horario[i]].forEach((v, k) => { total[k] += v; }));
  for (const [tipo, a, b, peso] of dados.arestas) {
    if (seChocam(dados, horario[a], horario[b])) total[COLUNA[tipo]] += peso;
  }
  return { curriculo: total[0], docente: total[1], alunos: total[2] };
}

/** Turmas do recorte que se chocam com a turma escolhida. */
export function choquesDaTurma(dados: Dados, horario: string[], turma: number): Choque[] {
  const lista = new Map<number, Choque>();
  for (const [tipo, a, b, peso] of dados.arestas) {
    if ((a !== turma && b !== turma) || !seChocam(dados, horario[a], horario[b])) continue;
    const outra = a === turma ? b : a;
    const choque = lista.get(outra) ?? { turma: outra, curriculo: 0, docente: 0, alunos: 0 };
    choque[NOME[COLUNA[tipo]]] += peso;
    lista.set(outra, choque);
  }
  return [...lista.values()].sort((x, y) => y.alunos - x.alunos || y.curriculo - x.curriculo);
}

/** Escreve o horário como "Ter N1 a N3, Qui N1". */
export function descrever(aulas: number[]) {
  const partes: string[] = [];
  const ordenadas = [...aulas].sort((a, b) => a - b);
  for (let i = 0; i < ordenadas.length;) {
    const inicio = ordenadas[i];
    let fim = inicio;
    while (ordenadas[i + 1] === fim + 1 && AULAS[(fim + 1) % AULAS_POR_DIA][0] === AULAS[inicio % AULAS_POR_DIA][0]
      && Math.floor((fim + 1) / AULAS_POR_DIA) === Math.floor(inicio / AULAS_POR_DIA)) { fim += 1; i += 1; }
    i += 1;
    const nome = (a: number) => AULAS[a % AULAS_POR_DIA];
    partes.push(`${DIAS[Math.floor(inicio / AULAS_POR_DIA)]} ${nome(inicio)}${fim > inicio ? ` a ${nome(fim)}` : ''}`);
  }
  return partes.join(', ');
}

export function mediana(valores: number[]) {
  const v = [...valores].sort((a, b) => a - b);
  const meio = v.length >> 1;
  return v.length % 2 ? v[meio] : (v[meio - 1] + v[meio]) / 2;
}

/** Uma linha por disciplina: a previsão é da disciplina, mesmo quando ela tem mais de uma turma. */
export function disciplinas(dados: Dados) {
  return [...new Map(dados.turmas.map((t) => [t.codigo, t])).values()].map((t) => ({ ...t, erro: t.previsto - t.matriculados }));
}

/** Mediana, menor e maior valor das execuções de uma configuração. */
export function resumir(dados: Dados, configuracao: string, medida: 'curriculo' | 'alunos') {
  const v = dados.execucoes.filter((e) => e.configuracao === configuracao).map((e) => e[medida]);
  return { n: v.length, mediana: mediana(v), menor: Math.min(...v), maior: Math.max(...v) };
}
