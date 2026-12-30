import { useState } from 'react';
import { disciplinas } from './calculos.ts';
import { dados, numero } from './dados.ts';

const LISTA = disciplinas(dados).sort((a, b) => Math.abs(b.erro) - Math.abs(a.erro));
const ERRO_MEDIO = LISTA.reduce((s, d) => s + Math.abs(d.erro), 0) / LISTA.length;
const ACIMA = LISTA.filter((d) => d.erro > 0).length;

const LARGURA = 640, ALTURA = 420, ESQUERDA = 48, BASE = 372, MAXIMO = 300;
const x = (v: number) => ESQUERDA + (v / MAXIMO) * (LARGURA - ESQUERDA - 16);
const y = (v: number) => BASE - (v / MAXIMO) * (BASE - 14);

export function Previsao() {
  const [ativa, setAtiva] = useState(LISTA[0].codigo);
  const d = LISTA.find((l) => l.codigo === ativa)!;
  return (
    <>
      <h2>Quanto a previsão errou</h2>
      <div className="cartoes">
        <div className="quadro"><span>Disciplinas</span><strong>{LISTA.length}</strong><small>das {dados.turmas.length} turmas</small></div>
        <div className="quadro"><span>Erro médio</span><strong>{numero(ERRO_MEDIO)}</strong><small>alunos</small></div>
        <div className="quadro"><span>Maior erro</span><strong>{numero(Math.abs(LISTA[0].erro))}</strong><small>alunos, em {LISTA[0].codigo}</small></div>
      </div>
      <div className="semana">
        <div className="quadro">
          <h3>Matrícula prevista e real</h3>
          <p className="suave">Cada ponto é uma disciplina em 2019.2. Sobre a linha, a previsão acertou; acima dela, previu alunos a mais.</p>
          <div className="rolagem">
            <svg viewBox={`0 0 ${LARGURA} ${ALTURA}`} className="pontos" role="img" aria-label="Matrícula prevista contra a real em 32 disciplinas. Os números estão na tabela abaixo.">
              {[0, 100, 200, 300].map((v) => (
                <g key={v}>
                  <line x1={x(0)} x2={x(MAXIMO)} y1={y(v)} y2={y(v)} className="guia" />
                  <text x={x(0) - 8} y={y(v) + 4} textAnchor="end">{v}</text>
                  <text x={x(v)} y={BASE + 20} textAnchor="middle">{v}</text>
                </g>
              ))}
              <line x1={x(0)} y1={y(0)} x2={x(MAXIMO)} y2={y(MAXIMO)} className="acerto" />
              <text x={x(MAXIMO / 2)} y={ALTURA - 8} textAnchor="middle">Matrícula real</text>
              <text transform={`translate(12 ${y(MAXIMO / 2)}) rotate(-90)`} textAnchor="middle">Prevista</text>
              {[...LISTA].sort((a, b) => Number(a.codigo === ativa) - Number(b.codigo === ativa)).map((p) => (
                <g key={p.codigo} onMouseEnter={() => setAtiva(p.codigo)} onClick={() => setAtiva(p.codigo)}>
                  <circle cx={x(p.matriculados)} cy={y(p.previsto)} r="14" fill="transparent" />
                  <circle cx={x(p.matriculados)} cy={y(p.previsto)} r={p.codigo === ativa ? 8 : 5.5} className={p.codigo === ativa ? 'ponto ativo' : 'ponto'} />
                </g>
              ))}
            </svg>
          </div>
        </div>
        <aside className="quadro" aria-live="polite">
          <h3>{d.codigo}</h3>
          <p>{d.nome}</p>
          <dl>
            <dt>Prevista</dt><dd>{numero(d.previsto)}</dd>
            <dt>Real</dt><dd>{d.matriculados}</dd>
            <dt>Diferença</dt><dd>{numero(Math.abs(d.erro))} {d.erro > 0 ? 'a mais' : 'a menos'}</dd>
          </dl>
          <p className="suave">Passe o mouse ou toque em um ponto para ver outra disciplina.</p>
        </aside>
      </div>
      <p>A previsão ficou acima do real em {ACIMA} das {LISTA.length} disciplinas. Ela foi feita com uma regressão Ridge, treinada só com dados até 2019.1.</p>
      <details className="quadro">
        <summary>Ver tabela</summary>
        <div className="rolagem">
          <table>
            <thead><tr><th>Código</th><th>Disciplina</th><th>Prevista</th><th>Real</th><th>Diferença</th></tr></thead>
            <tbody>{LISTA.map((l) => <tr key={l.codigo}><td>{l.codigo}</td><td>{l.nome}</td><td>{numero(l.previsto)}</td><td>{l.matriculados}</td><td>{l.erro > 0 ? '+' : ''}{numero(l.erro)}</td></tr>)}</tbody>
          </table>
        </div>
      </details>
    </>
  );
}
