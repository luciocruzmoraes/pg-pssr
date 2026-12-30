# PG-PSSR: pacote de dados e reprodução

**Natureza do trabalho:** ensaio computacional com **dados reais** da UFRN, extraídos do portal de
dados abertos <https://dados.ufrn.br>. Nenhum dado de matrícula foi simulado. A análise é retrospectiva:
nenhum horário foi aplicado na universidade.

Trabalho final de Experimentação em Computação Aplicada (PPGI/UTFPR), de Lúcio da Cruz de Moraes.

O pacote traz **os dados, o código exatamente como foi executado e os comandos** dos dois estudos
executados:

| Estudo | O que faz | Resultado principal |
|---|---|---|
| **Etapa 1: previsão** | Compara 5 métodos de previsão de matrículas (naïve, média móvel, Ridge, SARIMA, Random Forest) em 4.300 componentes curriculares | Tabela IV do texto |
| **Piloto PG-PSSR** | Algoritmo memético guiado por previsão, em 40 turmas reais de 2019.2; 4 configurações × 30 sementes = 120 execuções | Tabela V do texto |

O protocolo no ITC2019 é trabalho futuro e não tem dados.

> **Sobre este repositório:** os arquivos brutos da UFRN (`data_ufrn/bruto/` e `data_ufrn/catalogo/`)
> não estão versionados, porque são grandes e trazem nomes e SIAPE de docentes e notas de discentes.
> Baixe-os do portal com `python baixar_dados.py`. A análise da Etapa 1 e a verificação do piloto rodam
> sem eles; a amostra, o experimento e o piloto precisam deles. O texto completo está em
> [documentos/Trabalho_Final_PG-PSSR.pdf](documentos/Trabalho_Final_PG-PSSR.pdf).

---

## 1. CSV dos dados

Os arquivos de dados da entrega estão em **`CSV_dos_dados/`**. São cópias, sem alteração, dos
arquivos gerados nos experimentos.

| Arquivo | Linhas | Conteúdo |
|---|---|---|
| `dados_etapa1_amostra.csv` | 4.300 | Um componente por linha: estrato, bloco, regime da série, base e motivo de exclusão |
| `dados_etapa1_resultados.csv` | 18.300 | Componente × método (3.660 × 5): MAE, RMSE, MAPE e MASE |
| `dados_etapa1_ufrn.xlsx` | — | Os dois arquivos acima, mais uma aba com o dicionário de colunas |
| `piloto_resultados.csv` | 120 | Uma execução por linha (configuração × semente) |
| `piloto_solucoes.csv` | 4.800 | Horário final de cada turma em cada execução (120 × 40) |
| `piloto_turmas_previsoes.csv` | 40 | Turmas do recorte, com a previsão Ridge e o peso z |
| `analise_folga_grupos.csv` | 6 | Complemento de 29/12/2026, fora da entrega: resumo da folga por grupo (seção 8) |

Os CSV da Etapa 1 usam UTF-8 com BOM, para abrir corretamente no Excel; os do piloto, UTF-8. O separador de colunas é a vírgula e o
separador decimal é o **ponto**.

### Dicionário de colunas

**Etapa 1** (`dados_etapa1_*`)

| Coluna | Descrição |
|---|---|
| `id_componente` | Identificador do componente curricular no portal dados.ufrn.br |
| `codigo`, `nome` | Código e nome do componente |
| `unidade_responsavel` | Unidade acadêmica responsável (estrato da amostra) |
| `nivel_ensino` | Graduação, técnico ou lato sensu |
| `bloco_historico` | curto (4 a 10 observações) ou longo (mais de 10) |
| `regime_serie` | correlação serial baixa ou alta: \|ACF1\| abaixo ou acima de 0,2502 (a mediana) |
| `base` | semestral, ou anual quando a oferta é alternada |
| `n_semestres`, `n_observacoes` | Períodos com oferta e observações na base da série |
| `acf1` | Correlação serial de defasagem 1, calculada sobre o histórico completo |
| `regime_oferta`, `oferta_alternada` | Regularidade da oferta |
| `avaliavel` | Verdadeiro se há ponto de teste com janela de defasagens completa |
| `motivo_exclusao` | Por que o componente não é avaliável (vazio quando é) |
| `metodo` | `naive`, `media_movel`, `sarima`, `regressao_linear` (= Ridge, α = 1) ou `random_forest` |
| `mae`, `rmse`, `mape`, `mase` | Erros de previsão no teste do componente (em alunos; MAPE em %) |
| `n_teste` | Número de pontos de teste do componente |
| `sarima_tier` | Ajuste efetivo do SARIMA: `sarima`, `arima` ou `falha` (contingência pelo último valor de treino) |

**Piloto** (`piloto_*`)

| Coluna | Descrição |
|---|---|
| `arm` | Configuração: `estatico`, `heuristico`, `reforco_uniforme` ou `pg_pssr_ridge` |
| `seed` | Semente da busca (0 a 29), a mesma em todas as configurações |
| `valid` | Solução viável (H = 0) |
| `C_p` | Custo curricular: pares em conflito ponderados pelas células curriculares compartilhadas |
| `H` | Pares de turmas com docente comum e sobreposição de horário |
| `coenroll_pairs` | Alunos em comum entre turmas no mesmo horário, somados par a par (G₀ no texto). Apesar do nome, não é a contagem de pares |
| `target`, `hit` | Alvo comum (0,9 × C_p do horário observado = 144) e se foi atingido |
| `restricted_evaluations` | Consultas até atingir o alvo, ou o orçamento (T_r no texto) |
| `evaluations` | Orçamento consumido (6.000) |
| `seconds` | Tempo de relógio da execução (varia de máquina para máquina) |
| `eval_construction`, `eval_repair`, `eval_local`, `eval_evolution` | Consultas gastas em cada fase |
| `turma`, `pattern` (soluções) | Turma e padrão semanal de horário escolhido |
| `predicted`, `z`, `actual_enrollment` (previsões) | Previsão Ridge, peso normalizado e matrícula realizada |

---

## 2. Passo a passo da geração dos dados

### Etapa 1: previsão de matrículas

1. **Coleta.** `demanda.coleta` consulta a API CKAN do portal e encontra, pelo **nome** do recurso
   ("Turmas de 2019.2", "Matrículas de 2019.2"), os arquivos de turmas e de matrículas de cada período
   de 2007.1 a 2025.2. O nome do recurso é usado porque os nomes dos arquivos mudam de ano para ano.
   São 40 períodos, incluindo os emergenciais 2020.5 e 2020.6.
2. **Agregação por período.** Para cada período, o script baixa os dois arquivos e:
   - descarta as turmas excluídas;
   - deixa uma linha por turma (o portal repete a turma uma vez por docente);
   - deixa uma linha por aluno e turma (o portal repete o aluno uma vez por unidade de avaliação).

   Depois soma as matrículas por componente, grava `data_ufrn/demanda/demanda-AAAA.S.csv` e **apaga o
   bruto** (cerca de 70 MB por período). Total: **5.955.243 matrículas** de 27.743 componentes.
3. **Amostra.** `demanda.amostra`:
   - monta a série de cada componente;
   - cruza com o catálogo de componentes para obter a unidade responsável;
   - agrega em base anual as séries de oferta alternada;
   - calcula o comprimento e a correlação serial de defasagem 1;
   - estratifica por unidade em 2 × 2 (histórico curto/longo × correlação serial baixa/alta), com
     pelo menos 15 componentes por célula.

   Saída: `amostra_53.csv`, com 4.300 componentes de 26 unidades.
4. **Experimento.** `demanda.experimento`:
   - roda os 5 métodos em cada componente, com origem de teste k = min(max(⌈0,7n⌉, 3), n − 1);
   - treina só com linhas anteriores ao alvo;
   - agrupa Ridge e Random Forest, com 3 defasagens;
   - usa no SARIMA uma grade reduzida, com o último valor como contingência em caso de falha;
   - fixa a semente em 42.

   Saída: `resultados_53/resultados_por_componente.csv`. Dos 4.300 componentes, 3.660 têm ponto de
   teste avaliável.
5. **Análise.** `demanda.analise` aplica Friedman, a diferença crítica de Nemenyi e Wilcoxon pareado
   com Holm, por bloco, com α = 0,05. Saída: `ranks_mae.csv`, que é a Tabela IV do texto.
6. **CSV da entrega.** `tmp/revisao/gerar_dados_csv.py` monta `dados_etapa1_amostra.csv`,
   `dados_etapa1_resultados.csv` e o `.xlsx` a partir de 3 e 4. Antes de gravar, confere as contagens
   do texto (4.300, 3.660 e 18.300).

### Piloto do PG-PSSR

`output/ensaio_pg_pssr/piloto_ufrn.py`, numa única execução:

1. Lê os arquivos reais de 2019.2: turmas, matrículas, currículo e catálogo de componentes
   (`data_ufrn/bruto/`).
2. Monta a instância: 4.256 turmas, padrões semanais e arestas de conflito (curricular, docente e
   co-matrícula), com janelas de datas.
3. Treina o Ridge (α = 1) **só até 2019.1** sobre as séries agregadas (30.171 linhas, 3 defasagens)
   e prevê 2019.2. Depois seleciona o recorte: 40 de 67 turmas elegíveis.
4. Executa as 4 configurações × 30 sementes e grava `resultados.csv`, `solucoes.csv`, as previsões,
   os domínios, os padrões e as arestas. Também grava `manifesto.json`, com o SHA-256 de cada insumo e
   de cada arquivo de código, os parâmetros, o comando e as versões.

`verificar_resultados.py` recalcula, de forma independente e a partir dos CSV, as pontuações das 120
soluções (`verificacao.json`).

Nenhum dado é inventado: os horários são resultados da busca sobre dados reais. As duas rodadas
diagnósticas anteriores (`piloto_ufrn_rodada1.py`, `piloto_ufrn_rodada2.py`, com saídas em `dados/` e
`dados_reparo/`) estão preservadas.

---

## 3. Screenshots

As imagens em `screenshots/` são capturas das páginas do portal dados.ufrn.br de onde vêm os dados
(tiradas em 03/11/2026).

| Imagem | O que mostra | Onde entra |
|---|---|---|
| `01_portal_turmas.png` | Conjunto "Turmas", com um recurso CSV por período | Passos 1 e 2 da Etapa 1 e passo 1 do piloto: liga turma a componente, docente e horário |
| `02_portal_matriculas-componentes.png` | Conjunto "Matrículas em Componentes", com um recurso por período ("Matrículas de 2019.2"…) | Passo 2 da Etapa 1: os nomes dos recursos são o que `demanda.coleta` usa para achar cada período |
| `03_portal_componentes-curriculares.png` | Catálogo de componentes (presenciais, semipresenciais e EaD) | Passo 3 da Etapa 1: dá a unidade responsável, que é o estrato da amostra |
| `04_portal_curriculo-componente.png` | Componentes de cada currículo de graduação | Passo 2 do piloto: define os conflitos curriculares (C_p) |

Para baixar um arquivo à mão: abra a página do conjunto, clique em **Explorar** no período desejado e
depois em **Baixar**. `baixar_dados.py` faz o mesmo pela API.

A saída de terminal de cada etapa da reprodução descrita na seção 6 está em texto, na pasta `logs/`.

---

## 4. Comandos

Todos os comandos são de PowerShell, no Windows. Os parâmetros são os mesmos da rodada original.

### Preparar o ambiente (na raiz do pacote)

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### Baixar os dados brutos do portal (necessário para refazer a amostra, o experimento e o piloto)

```powershell
.venv\Scripts\python.exe baixar_dados.py            # baixa os brutos e gera as 40 séries com demanda.coleta
.venv\Scripts\python.exe baixar_dados.py --conferir # só confere os arquivos presentes contra SHA256SUMS.txt
```

### Etapa 1, exatamente como foi rodada (na pasta `GeneticAlgorithmsSchedullingProblem-main`)

```powershell
$A='data_ufrn/amostra_53.csv'
$R='data_ufrn/resultados_53'
python -m demanda.coleta --since 2007.1 --until 2025.2
python -m demanda.amostra --out $A
python -m demanda.experimento --sample $A --out $R
python -m demanda.analise --amostra $A --resultados $R/resultados_por_componente.csv
```

### Piloto, exatamente como foi rodado (na raiz do pacote)

```powershell
.venv/Scripts/python.exe output/ensaio_pg_pssr/piloto_ufrn.py --out output/ensaio_pg_pssr/dados_ufrn
.venv/Scripts/python.exe output/ensaio_pg_pssr/verificar_resultados.py
```

### CSV da entrega

```powershell
.venv/Scripts/python.exe tmp/revisao/gerar_dados_csv.py
```

### Análise da folga (complemento, seção 8; não precisa dos dados brutos)

```powershell
.venv/Scripts/python.exe analise_folga.py
.venv/Scripts/python.exe -m unittest discover -s testes -v
```

### Reproduzir tudo sem sobrescrever os originais e comparar

```powershell
powershell -ExecutionPolicy Bypass -File reproduzir.ps1
```

`reproduzir.ps1` roda as mesmas etapas, mas grava em pastas com sufixo `_reproduzido`/`_reproduzida`.
No fim, `comparar.py` confere cada saída contra o original.

---

## 5. Versões dos softwares

| Software | Versão |
|---|---|
| Sistema operacional | Windows 11 Pro (10.0.26300) |
| Python | 3.13.14 |
| NumPy | 2.5.2 |
| pandas | 3.0.5 |
| SciPy | 1.18.0 |
| scikit-learn | 1.9.0 (Ridge e Random Forest) |
| statsmodels | 0.14.6 (SARIMA; só na Etapa 1) |
| curl | 8.21.0 (Windows), usado pela coleta |

A lista completa e exata do ambiente (`pip freeze`) está em `requirements.txt`. Os pacotes foram
instalados em 19/08/2026, antes da rodada preditiva de 14/09/2026 e do piloto de 08/10/2026.

---

## 6. Verificação da reprodução

Antes do envio (03/11/2026), o pacote foi executado a partir desta pasta, com o mesmo ambiente, e
`comparar.py` conferiu cada saída contra o original. A saída completa está em `logs/`.

| Etapa | Saída reproduzida × original | Resultado | Tempo |
|---|---|---|---|
| Amostra (`demanda.amostra`) | 4.300 componentes, todas as colunas | **idêntica** | segundos |
| Experimento (`demanda.experimento`) | 18.300 linhas (componente × método) | **idêntica**, exceto a 13ª–15ª casa decimal do Random Forest (diferença máxima de 1,1 × 10⁻¹³ aluno no MAE), efeito da ordem das somas em ponto flutuante | 814 s |
| Análise (`demanda.analise`) | ranks médios, p de Friedman e CD de Nemenyi (Tabela IV) | **idêntica** | segundos |
| Piloto (`piloto_ufrn.py`) | `resultados.csv` (120), `solucoes.csv` (4.800), previsões (40), treino (30.171) | **idênticos**; só o tempo de relógio muda | ~2 min |

| Log | Conteúdo |
|---|---|
| `logs/1_amostra.txt` | estratificação: células por unidade e contagens |
| `logs/2_experimento.txt` | progresso dos 4.300 componentes e tempo total |
| `logs/3a_analise_reproducao.txt` | Friedman, Nemenyi e Wilcoxon-Holm sobre a reprodução |
| `logs/3b_analise_resultados_originais.txt` | a mesma análise sobre os resultados originais |
| `logs/4_piloto.txt` | as 120 execuções (C_p, H e viabilidade) e o resumo por configuração |
| `logs/5_comparacao.txt` | saída de `comparar.py` e as diferenças máximas da Etapa 1 |
| `logs/6_folga.txt` | saída de `analise_folga.py` (complemento, seção 8) |

Além disso, o código e os 30 arquivos de entrada do piloto conferem **byte a byte** com os SHA-256
gravados em `manifesto.json` na rodada original. A integridade de todos os arquivos do pacote pode
ser conferida por `SHA256SUMS.txt`.

## 7. Limitações declaradas

- O portal é atualizado pela UFRN. Um arquivo baixado hoje pode diferir do usado em 2026, e
  `baixar_dados.py` avisa quando isso acontece. Em 03/11/2026, por exemplo, o `turmas-2019.2.csv`
  baixado era idêntico ao usado, mas o `cursos-de-graduacao.csv` já tinha mudado. Esse arquivo não
  entra nos dois experimentos. `SHA256SUMS.txt` traz os hashes dos arquivos usados, para conferência.
- Na Etapa 1, ACF, tendência, comprimento e regime de oferta foram calculados com o histórico completo.
  Por isso a rodada é exploratória (Seção V do texto).
- No piloto, a coluna `seconds` (tempo de relógio) varia de máquina para máquina. As demais colunas são
  determinísticas.

## 8. Complemento: onde o Random Forest ganha com folga

Análise feita em 29/12/2026, depois do trabalho final, a partir de uma pergunta recebida no LinkedIn:
o quase empate entre Random Forest (RF) e naïve no rank médio esconde um grupo em que o RF vale a pena?

A folga é quanto o RF errou a menos, em proporção ao naïve: `(MAE naïve − MAE RF) / MAE naïve`. O grupo
"zigue-zague" reúne os componentes com autocorrelação de defasagem 1 negativa (`acf1 < 0`): em geral,
um valor alto é seguido de um baixo.

| Grupo | Componentes | RF vence | RF vence com folga ≥ 20% | MAE médio RF | MAE médio naïve |
|---|---|---|---|---|---|
| Todos | 3.660 | 50,2% | 33,7% | 14,8 | 16,5 |
| Zigue-zague | 1.005 | 65,4% | 50,5% | 13,7 | 21,8 |
| Demais | 2.655 | 44,5% | 27,3% | 15,2 | 14,5 |

Sem o 1% de componentes em que o RF mais ganhou (37), o MAE médio geral quase empata (13,8 contra 14,1),
mas a vantagem no grupo zigue-zague continua (12,5 contra 16,9).

**Limitações:** a análise é exploratória. O grupo foi definido depois de ver os resultados, sem teste
estatístico próprio, e o `acf1` usa o histórico completo, inclusive o período de teste. Por isso, ela
ainda não serve como regra para escolher o modelo; para isso, seria preciso calcular o `acf1` só com o
treino e avaliar a escolha em dados novos.

Saídas: `CSV_dos_dados/analise_folga_grupos.csv` e `logs/6_folga.txt`.

## 9. Interface

![Aba Resultado da interface, com a comparação das quatro configurações](interface/tela.png)

Uma página em React, na pasta `interface/`, mostra os resultados já gravados. Ela não roda o experimento de novo
e não precisa dos dados brutos.

| Aba | O que mostra |
|---|---|
| Resultado | Alunos em choque e custo curricular das 4 configurações, com o horário real como referência |
| Horário | A semana das 40 turmas, real ou encontrada em cada uma das 120 execuções, e os choques de cada turma |
| Previsão | Matrícula prevista e real das 32 disciplinas do piloto |
| Métodos | Posição média dos 5 métodos da Etapa 1 e o grupo zigue-zague da seção 8 |

Abra no navegador: <https://luciocruzmoraes.github.io/pg-pssr/>. Para rodar no seu computador, com o Node.js 24:

```powershell
cd interface
npm ci
npm run dev
```

O endereço é <http://localhost:5174>. Os testes, com `npm test`, recalculam o custo das 120 execuções e conferem os
números com os CSV da entrega. Para refazer `src/dados.json`, use `python interface/preparar_dados.py` na raiz.

**Ao ler os resultados:** o horário real tem 42 alunos em choque, menos que os 77 do PG-PSSR. Os alunos se
matricularam já conhecendo aquele horário, o que favorece o real nessa medida. No custo curricular, o PG-PSSR tem
mediana de 120, contra 160 do horário real.

## Estrutura

```
documentos/                             trabalho final e canvas em PDF
CSV_dos_dados/                          arquivos de dados da entrega (seção 1)
screenshots/                            páginas do portal de origem (seção 3)
logs/                                   saída de terminal da verificação (seção 6)
GeneticAlgorithmsSchedullingProblem-main/
  demanda/                              Etapa 1: coleta, amostra, experimento, análise
  uctp/                                 instância, avaliação e horários (usados pelo piloto)
  data_ufrn/bruto/                      brutos do portal usados pelo piloto (não versionados)
  data_ufrn/catalogo/                   catálogo de componentes (não versionado)
  data_ufrn/demanda/                    40 séries agregadas por período (saída da coleta)
  data_ufrn/_meta/                      respostas da API CKAN usadas pela coleta
  data_ufrn/amostra_53.csv              amostra da Etapa 1
  data_ufrn/resultados_53/              resultados da Etapa 1
output/ensaio_pg_pssr/                  piloto: código, rodadas diagnósticas e saídas
output/dados/                           CSV da Etapa 1 gerados para o texto
tmp/revisao/gerar_dados_csv.py          gera os CSV da Etapa 1
analise_folga.py  testes/                complemento: folga entre Random Forest e naïve (seção 8)
interface/                              tela em React com os resultados (seção 9)
baixar_dados.py  reproduzir.ps1  comparar.py  requirements.txt  SHA256SUMS.txt
```
