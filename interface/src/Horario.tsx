import { Fragment, useMemo, useState } from 'react';
import { AULAS, AULAS_POR_DIA, choquesDaTurma, custo, descrever, DIAS, horarioReal } from './calculos.ts';
import { CONFIGURACOES, dados, ROTULOS } from './dados.ts';

const REAL = horarioReal(dados);
const TURNOS: Record<string, string> = { M: 'Manhã', T: 'Tarde', N: 'Noite' };

function plural(n: number, um: string, varios: string) {
  return `${n} ${n === 1 ? um : varios}`;
}

export function Horario() {
  const [verReal, setVerReal] = useState(false);
  const [configuracao, setConfiguracao] = useState('pg_pssr_ridge');
  const [semente, setSemente] = useState(0);
  const [escolhida, setEscolhida] = useState<number | null>(null);

  const encontrado = dados.execucoes.find((e) => e.configuracao === configuracao && e.semente === semente)!.horario;
  const horario = verReal ? REAL : encontrado;
  const total = custo(dados, horario);
  const mudaram = encontrado.flatMap((p, i) => (p !== REAL[i] ? [i] : []));

  const celulas = useMemo(() => {
    const c: number[][] = Array.from({ length: DIAS.length * AULAS_POR_DIA }, () => []);
    horario.forEach((padrao, turma) => dados.padroes[padrao].forEach((aula) => c[aula].push(turma)));
    return c;
  }, [horario]);
  const choques = escolhida === null ? [] : choquesDaTurma(dados, horario, escolhida);
  const emChoque = new Set(choques.map((c) => c.turma));
  const classe = (t: number) => (t === escolhida ? 'turma escolhida' : emChoque.has(t) ? 'turma choque' : 'turma');

  return (
    <>
      <h2>A semana das 40 turmas</h2>
      <div className="controles">
        <div className="alternar" role="group" aria-label="Horário mostrado">
          <button aria-pressed={verReal} onClick={() => setVerReal(true)}>Real</button>
          <button aria-pressed={!verReal} onClick={() => setVerReal(false)}>Encontrado</button>
        </div>
        <label>Configuração
          <select value={configuracao} disabled={verReal} onChange={(e) => setConfiguracao(e.target.value)}>
            {CONFIGURACOES.map((c) => <option key={c.id} value={c.id}>{c.nome}</option>)}
          </select>
        </label>
        <label>Execução
          <select value={semente} disabled={verReal} onChange={(e) => setSemente(Number(e.target.value))}>
            {Array.from({ length: 30 }, (_, i) => <option key={i} value={i}>{i + 1} de 30</option>)}
          </select>
        </label>
      </div>
      <div className="cartoes">
        <div className="quadro"><span>Alunos em choque</span><strong>{total.alunos}</strong><small>{verReal ? 'horário real' : `real: ${dados.observado.alunos}`}</small></div>
        <div className="quadro"><span>Custo curricular</span><strong>{total.curriculo}</strong><small>{verReal ? 'horário real' : `real: ${dados.observado.curriculo}`}</small></div>
        <div className="quadro"><span>Turmas que mudaram</span><strong>{verReal ? '–' : mudaram.length}</strong><small>de {dados.turmas.length}</small></div>
      </div>
      <div className="semana">
        <div className="rolagem quadro">
          <div className="grade">
            <span />
            {DIAS.map((d) => <b key={d}>{d}</b>)}
            {AULAS.map((aula, a) => (
              <Fragment key={aula}>
                {aula.endsWith('1') && <span className="turno">{TURNOS[aula[0]]}</span>}
                <span className="aula">{aula}</span>
                {DIAS.map((d, dia) => (
                  <div className="celula" key={d}>
                    {celulas[dia * AULAS_POR_DIA + a].map((t) => (
                      <button key={t} className={classe(t)} title={dados.turmas[t].nome} aria-pressed={t === escolhida}
                        onClick={() => setEscolhida(t === escolhida ? null : t)}>{ROTULOS[t]}</button>
                    ))}
                  </div>
                ))}
              </Fragment>
            ))}
          </div>
        </div>
        <aside className="quadro" aria-live="polite">
          {escolhida === null
            ? (
              <>
                <p className="suave">Clique em uma turma para ver o horário real, o encontrado e com quem ela se choca.</p>
                {!verReal && <h4>Turmas que mudaram</h4>}
                {!verReal && mudaram.map((t) => <button key={t} className="turma" title={dados.turmas[t].nome} onClick={() => setEscolhida(t)}>{ROTULOS[t]}</button>)}
              </>
            )
            : <Detalhe turma={escolhida} horario={horario} encontrado={encontrado} choques={choques} />}
        </aside>
      </div>
    </>
  );
}

function Detalhe({ turma, horario, encontrado, choques }: {
  turma: number; horario: string[]; encontrado: string[]; choques: ReturnType<typeof choquesDaTurma>;
}) {
  const t = dados.turmas[turma];
  const [curriculoFora, , alunosFora] = t.opcoes[horario[turma]];
  return (
    <>
      <h3>{ROTULOS[turma]}</h3>
      <p>{t.nome}</p>
      <dl>
        <dt>Matriculados na disciplina</dt><dd>{t.matriculados}</dd>
        <dt>Horário real</dt><dd>{descrever(dados.padroes[t.observado])}</dd>
        <dt>Horário encontrado</dt><dd>{encontrado[turma] === t.observado ? 'o mesmo' : descrever(dados.padroes[encontrado[turma]])}</dd>
      </dl>
      <h4>Choques entre as 40 turmas</h4>
      {choques.length === 0 ? <p className="suave">Nenhum.</p> : (
        <ul>
          {choques.map((c) => (
            <li key={c.turma}>
              <b>{ROTULOS[c.turma]}</b>
              {[c.alunos && plural(c.alunos, 'aluno em comum', 'alunos em comum'), c.curriculo && `custo curricular ${c.curriculo}`, c.docente && 'mesmo docente'].filter(Boolean).join(', ')}
            </li>
          ))}
        </ul>
      )}
      <h4>Choques com as outras turmas da universidade</h4>
      <p>{alunosFora || curriculoFora ? `${plural(alunosFora, 'aluno em comum', 'alunos em comum')}, custo curricular ${curriculoFora}` : 'Nenhum.'}</p>
    </>
  );
}
