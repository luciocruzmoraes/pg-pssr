import { resumir } from './calculos.ts';
import { CONFIGURACOES, dados, numero } from './dados.ts';

type Medida = 'alunos' | 'curriculo';

function Grafico({ medida, titulo, sobre }: { medida: Medida; titulo: string; sobre: string }) {
  const linhas = CONFIGURACOES.map((c) => ({ ...c, ...resumir(dados, c.id, medida) }));
  const real = dados.observado[medida];
  const maximo = Math.max(real, ...linhas.map((l) => l.maior)) * 1.12;
  const pos = (v: number) => `${(v / maximo) * 100}%`;
  return (
    <section className="quadro">
      <h3>{titulo}</h3>
      <p className="suave">{sobre}</p>
      <div className="barras">
        {linhas.map((l) => (
          <div className="linha" key={l.id} title={`${l.nome}: mediana ${numero(l.mediana)}, de ${l.menor} a ${l.maior}`}>
            <span className="rotulo">{l.nome}</span>
            <span className="trilho">
              <span className="barra" style={{ width: pos(l.mediana), background: l.cor }} />
              <span className="real" style={{ left: pos(real) }} />
            </span>
            <b>{numero(l.mediana)}</b>
          </div>
        ))}
      </div>
      <p className="legenda"><i /> Horário real: {real}</p>
    </section>
  );
}

export function Resultado() {
  const base = resumir(dados, 'heuristico', 'alunos').mediana;
  const guiado = resumir(dados, 'pg_pssr_ridge', 'alunos').mediana;
  const semPrevisao = resumir(dados, 'reforco_uniforme', 'alunos').mediana;
  return (
    <>
      <h2>A previsão não fez diferença</h2>
      <div className="cartoes">
        <div className="quadro"><span>Sem peso extra</span><strong>{numero(base)}</strong><small>alunos em choque</small></div>
        <div className="quadro"><span>Com peso extra</span><strong>{numero(semPrevisao)}</strong><small>alunos em choque</small></div>
        <div className="quadro"><span>Com peso e previsão</span><strong>{numero(guiado)}</strong><small>alunos em choque</small></div>
      </div>
      <p>O que reduziu os choques foi dar um peso extra às turmas com alunos em comum. Somar a previsão de matrículas a esse peso deu a mesma mediana, e o custo curricular subiu nos dois casos.</p>
      <div className="dupla">
        <Grafico medida="alunos" titulo="Alunos em choque" sobre="Alunos em comum entre turmas no mesmo horário, somados par a par. Menor é melhor." />
        <Grafico medida="curriculo" titulo="Custo curricular" sobre="Choques entre disciplinas do mesmo período de um curso. Menor é melhor." />
      </div>
      <p className="quadro nota">
        <strong>Por que o horário real tem só {dados.observado.alunos} alunos em choque?</strong> Os alunos se matricularam já conhecendo aquele horário e evitaram turmas que se chocavam. Isso favorece o horário real nessa medida.
      </p>
      <details className="quadro">
        <summary>Ver tabela</summary>
        <div className="rolagem">
          <table>
            <thead><tr><th>Configuração</th><th>O que usa</th><th>Alunos em choque</th><th>Menor a maior</th><th>Custo curricular</th><th>Menor a maior</th></tr></thead>
            <tbody>
              {CONFIGURACOES.map((c) => {
                const a = resumir(dados, c.id, 'alunos');
                const k = resumir(dados, c.id, 'curriculo');
                return <tr key={c.id}><td>{c.nome}</td><td>{c.sobre}</td><td>{numero(a.mediana)}</td><td>{a.menor} a {a.maior}</td><td>{numero(k.mediana)}</td><td>{k.menor} a {k.maior}</td></tr>;
              })}
              <tr><td>Horário real</td><td>2019.2</td><td>{dados.observado.alunos}</td><td>–</td><td>{dados.observado.curriculo}</td><td>–</td></tr>
            </tbody>
          </table>
        </div>
      </details>
      <p className="suave">Medianas de 30 execuções por configuração. As 40 turmas podem mudar de horário; as demais turmas da universidade ficam fixas e também contam nos choques.</p>
    </>
  );
}
