# Reproduz os dois estudos executados, com os mesmos comandos e parâmetros da rodada original.
# Uso, na raiz deste pacote, no PowerShell:
#   python -m venv .venv
#   .venv\Scripts\python.exe -m pip install -r requirements.txt
#   powershell -ExecutionPolicy Bypass -File reproduzir.ps1
#
# Nada é sobrescrito: cada saída vai para uma pasta com sufixo _reproduzido e, no fim,
# comparar.py confere tudo contra os resultados originais que vêm no pacote.
$ErrorActionPreference = 'Stop'
$Raiz = $PSScriptRoot
$Py = Join-Path $Raiz '.venv\Scripts\python.exe'
if (-not (Test-Path $Py)) { throw "Crie o ambiente antes: python -m venv .venv; .venv\Scripts\python.exe -m pip install -r requirements.txt" }

# ---- Etapa 1: previsão de matrículas (pasta do código) --------------------------------
Push-Location (Join-Path $Raiz 'GeneticAlgorithmsSchedullingProblem-main')
try {
    # As séries agregadas já vêm em data_ufrn/demanda. Para gerá-las de novo a partir do
    # portal, rode antes: python ..\baixar_dados.py (chama demanda.coleta --since 2007.1 --until 2025.2).
    Write-Host '[1/5] amostra estratificada (demanda.amostra)'
    New-Item -ItemType Directory -Force data_ufrn/amostra_reproduzida | Out-Null
    & $Py -m demanda.amostra --out data_ufrn/amostra_reproduzida/amostra_53.csv
    if ($LASTEXITCODE) { throw 'demanda.amostra falhou' }

    Write-Host '[2/5] cinco métodos sobre a amostra original (demanda.experimento; ~15 min)'
    & $Py -m demanda.experimento --sample data_ufrn/amostra_53.csv --out data_ufrn/resultados_53_reproduzido
    if ($LASTEXITCODE) { throw 'demanda.experimento falhou' }

    Write-Host '[3/5] análise estatística (demanda.analise), sobre a reprodução e sobre os resultados originais'
    & $Py -m demanda.analise --amostra data_ufrn/amostra_53.csv --resultados data_ufrn/resultados_53_reproduzido/resultados_por_componente.csv
    if ($LASTEXITCODE) { throw 'demanda.analise falhou' }
    New-Item -ItemType Directory -Force data_ufrn/ranks_dos_originais | Out-Null
    & $Py -m demanda.analise --amostra data_ufrn/amostra_53.csv --resultados data_ufrn/resultados_53/resultados_por_componente.csv --out data_ufrn/ranks_dos_originais
    if ($LASTEXITCODE) { throw 'demanda.analise falhou' }
} finally { Pop-Location }

# ---- Piloto do PG-PSSR (raiz do pacote) -----------------------------------------------
Push-Location $Raiz
try {
    Write-Host '[4/5] piloto PG-PSSR, 4 configurações x 30 sementes (~75 s)'
    & $Py output/ensaio_pg_pssr/piloto_ufrn.py --out output/ensaio_pg_pssr/dados_ufrn_reproduzido
    if ($LASTEXITCODE) { throw 'piloto_ufrn.py falhou' }

    Write-Host '[5/5] comparação com os resultados originais'
    & $Py comparar.py
} finally { Pop-Location }
