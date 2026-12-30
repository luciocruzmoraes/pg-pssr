import { useState } from 'react';
import { Horario } from './Horario.tsx';
import { Metodos } from './Metodos.tsx';
import { Previsao } from './Previsao.tsx';
import { Resultado } from './Resultado.tsx';

const ABAS = [
  { nome: 'Resultado', Tela: Resultado },
  { nome: 'Horário', Tela: Horario },
  { nome: 'Previsão', Tela: Previsao },
  { nome: 'Métodos', Tela: Metodos },
];

export function App() {
  const [aba, setAba] = useState(0);
  const { Tela } = ABAS[aba];
  return (
    <main>
      <h1>Prever matrículas ajuda a montar horários?</h1>
      <p className="abertura">
        Piloto com 40 turmas reais da UFRN, de 2019.2. Um algoritmo escolheu novos horários de quatro formas; só o <strong>PG-PSSR</strong> usa a previsão de matrículas.
      </p>
      <nav aria-label="Seções">
        {ABAS.map((a, i) => (
          <button key={a.nome} aria-current={i === aba ? 'page' : undefined} onClick={() => setAba(i)}>{a.nome}</button>
        ))}
      </nav>
      <Tela />
      <footer>
        Estudo retrospectivo, com dados de dados.ufrn.br. Nenhum horário foi aplicado na universidade.{' '}
        <a href="https://luciocruzmoraes.github.io/projetos/horarios-de-turmas">Sobre o projeto</a>{' · '}
        <a href="https://github.com/luciocruzmoraes/pg-pssr">Código</a>
      </footer>
    </main>
  );
}
