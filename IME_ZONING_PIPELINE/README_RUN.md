# IME Zoning | Exécution locale

Étude française semi-synthétique. Les reconnaissances CatNat sont observées. Les prix, volumes, pertes, frais et signaux sont des scénarios. Lire `METHODS.md` avant toute interprétation.

## Installation unique sous Windows PowerShell 5.1

Déposer le ZIP dans `Downloads`. Utiliser Python 64 bits 3.11 ou supérieur, de préférence 3.12. Le bloc utilise l'interpréteur Anaconda de Fredy et conserve la distribution PyTorch déjà installée si elle satisfait les minima. Utiliser un répertoire d'extraction neuf.

```powershell
$ErrorActionPreference = 'Stop'
$downloads = Join-Path $env:USERPROFILE 'Downloads'
$project = Join-Path $downloads 'IME_ZONING_PIPELINE'
Expand-Archive -LiteralPath (Join-Path $downloads 'IME_ZONING_PIPELINE.zip') -DestinationPath $project
Set-Location -LiteralPath $project
$py = Join-Path $env:USERPROFILE 'anaconda3\python.exe'
& $py -m pip install -r .\requirements.txt
if ($LASTEXITCODE -ne 0) { throw 'Installation incomplète' }
& $py -m unittest discover -s .\tests -v
if ($LASTEXITCODE -ne 0) { throw 'Tests en échec' }
```

Le dossier `C:\Users\fredy\Downloads\Data_IME` doit contenir les trois entrées suivantes, déjà décompressées comme dans le dépôt de données fourni. La géométrie reste au format GZIP.

- `raw\api_geo_communes_population.json`
- `raw\communes-100m.geojson.gz`
- `raw\gaspar_extracted\catnat_gaspar_2026-08-19.csv` ou un unique millésime de même schéma.

Les données brutes ne sont jamais modifiées. Les sous-dossiers `processed` et `metadata` reçoivent chacun une copie indexée par exécution. Le dossier `legacy` livré contient les quatre entrées nécessaires au seul audit V13.

## Diagnostic, puis campagne

```powershell
& $py .\run_ime_zoning.py --quick --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Diagnostic en échec' }
& $py .\run_ime_zoning.py --seed 42
if ($LASTEXITCODE -ne 0) { throw 'Campagne incomplète' }
```

Par défaut, `--device auto` choisit CUDA si PyTorch le détecte. Ajouter `--device cuda` pour interdire le repli CPU, ou `--device cpu` pour imposer le CPU. `--data-root` remplace la racine des données et `--out-dir` le parent des exécutions. Chaque lancement crée `runs\IME_YYYYMMDD_HHMMSS`. Le diagnostic utilise une répétition et des budgets réduits. Seule la campagne sans `--quick` génère `diagnostic=false`. Aucun résultat n'est valide en l'absence de `RESULTS_FREEZE.json`.

## Suivi et intégrité

Dans le répertoire du projet, suivre le dernier journal dans une seconde console avec `Get-Content -LiteralPath (Join-Path $last.FullName 'logs\run.log') -Tail 30 -Wait` après avoir défini `$last` comme ci-dessous.

```powershell
$last = Get-ChildItem -LiteralPath .\runs -Directory -Filter 'IME_*' | Sort-Object Name -Descending | Select-Object -First 1
& $py .\run_ime_zoning.py --verify $last.FullName
```

Après interruption uniquement, relancer la même commande de calcul avec `--resume $last.FullName` en conservant exactement les options d'origine. Une exécution figée refuse la reprise. Les phases économiques initiales sont recalculées, les groupes E06, scénarios E07 et étapes neuronales valides sont réutilisés. Ne pas ajouter de fichier à un dossier figé.

Pour LaTeX, charger `\usepackage{booktabs,graphicx}` puis appeler par exemple `\input{tables/T5_policy_results.tex}` depuis la copie du dossier de résultats. L'exécution Python ne nécessite aucune installation TeX.

