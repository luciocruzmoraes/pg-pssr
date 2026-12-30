import { useState } from 'react';
import { dados, numero } from './dados.ts';

const NOMES: Record<string, string> = {
  random_forest: 'Random Forest', naive: 'Último valor (naïve)', sarima: 'SARIMA', media_movel: 'Média móvel', regressao_linear: 'Ridge',
};
const BLOCOS = ['Todas', 'Histórico curto', 'Histórico longo', 'Autocorrelação alta', 'Autocorrelação baixa'];
const { blocos, erroMediano, grupos } = dados.metodos;
const duas = (v: number) => v.toLocaleString('pt-BR', { minimumFractionDigits: 2, maximumFractionDigits: 2 });
const milhar = (v: number) => v.toLocaleString('pt-BR', { useGrouping: true });
const pos = (v: number) => `${((v - 1) / 4) * 100}%`;

export function Metodos() {
  const [escolhido, setEscolhido] = useState(0);
  const bloco = blocos[escolhido];
  const linhas = Object.entries(bloco.posicoes).sort((a, b) => a[1] - b[1]);
  const [primeiro, segundo] = linhas;
  const empate = segundo[1] - primeiro[1] < bloco.diferenca;
  return (
    <>
      <h2>Qual método prevê melhor?</h2>
      <p>Antes do piloto, cinco métodos foram comparados em {milhar(blocos[0].n)} disciplinas. Em cada uma, o método com menor erro fica em 1º e o pior, em 5º.</p>
      <div className="controles">
        <label>Disciplinas
          <select value={escolhido} onChange={(e) => setEscolhido(Number(e.target.value))}>
            {BLOCOS.map((b, i) => <option key={b} value={i}>{b} ({milhar(blocos[i].n)})</option>)}
          </select>
        </label>
      </div>
      <section className="quadro nota">
        <h3>Posição média</h3>
        <p className="suave">De 1 a 5. Menor é melhor.</p>
        <div className="barras largas">
          {linhas.map(([m, v], i) => (
            <div className="linha" key={m}>
              <span className="rotulo">{NOMES[m]}</span>
              <span className="trilho eixo"><span className="posicao" style={{ left: pos(v), background: i === 0 ? 'var(--azul)' : 'var(--neutro)' }} /></span>
              <b>{duas(v)}</b>
            </div>
          ))}
          <div className="linha escala" aria-hidden="true"><span /><span className="trilho">{[1, 2, 3, 4, 5].map((n) => <i key={n} style={{ left: pos(n) }}>{n}º</i>)}</span><span /></div>
        </div>
        <p>{empate
          ? `${NOMES[primeiro[0]]} e ${NOMES[segundo[0]]} ficam empatados: a diferença entre eles é menor que ${duas(bloco.diferenca)}, o mínimo que o teste estatístico (Nemenyi) consegue separar.`
          : `${NOMES[primeiro[0]]} fica à frente: a vantagem passa de ${duas(bloco.diferenca)}, o mínimo que o teste estatístico (Nemenyi) consegue separar.`}</p>
      </section>
      <h2>Onde o Random Forest ganha</h2>
      <p>Em disciplinas "zigue-zague", em que um semestre mais cheio costuma ser seguido de um mais vazio, repetir o último valor erra muito. Nelas, o Random Forest vence mais vezes.</p>
      <div className="dupla">
        {([['zigue_zague', 'Zigue-zague', 'var(--azul)'], ['demais', 'Demais disciplinas', 'var(--neutro)']] as const).map(([id, nome, cor]) => (
          <section className="quadro" key={id}>
            <h3>{nome}</h3>
            <p className="suave">{milhar(grupos[id].n)} disciplinas</p>
            <p><strong className="grande">{numero(grupos[id].venceu)}%</strong> de vitórias do Random Forest sobre o último valor</p>
            <span className="trilho eixo cheio"><span className="barra" style={{ width: `${grupos[id].venceu}%`, background: cor }} /></span>
            <p className="suave">Erro médio: {numero(grupos[id].florestaErro)} alunos, contra {numero(grupos[id].ultimoErro)} do último valor.</p>
          </section>
        ))}
      </div>
      <p className="suave">A análise do zigue-zague é exploratória: o grupo foi definido depois de ver os resultados e ainda não serve como regra para escolher o método.</p>
      <details className="quadro">
        <summary>Ver tabela</summary>
        <div className="rolagem">
          <table>
            <thead><tr><th>Método</th>{BLOCOS.map((b) => <th key={b}>{b}</th>)}<th>Erro mediano (alunos)</th></tr></thead>
            <tbody>{Object.keys(blocos[0].posicoes).map((m) => <tr key={m}><td>{NOMES[m]}</td>{blocos.map((b, i) => <td key={i}>{duas(b.posicoes[m])}</td>)}<td>{numero(erroMediano[m])}</td></tr>)}</tbody>
          </table>
        </div>
      </details>
    </>
  );
}
