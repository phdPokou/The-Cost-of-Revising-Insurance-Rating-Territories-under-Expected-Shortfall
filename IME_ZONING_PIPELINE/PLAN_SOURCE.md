# ZONING | Plan d’implémentation Python et protocole expérimental

**Nouvelle étude IME · 20 décembre 2026 · Spécification de développement**

Ce document décrit le programme à construire. Les commandes et les noms de modules constituent son interface cible. Aucun entraînement de la nouvelle version, aucune validation de données NFIP et aucune mesure de vitesse sur la machine de l’auteur ne sont annoncés. Les valeurs de réglage ci-dessous sont des choix de conception à examiner sur développement, à figer avant confirmation et à distinguer d’une calibration actuarielle.

## 1. Résultat scientifique à reproduire

**Question.** Sur un même marché, avec les mêmes informations, combien vaut le droit de réviser les territoires lorsque le concurrent peut déjà réviser ses prix dans la meilleure carte fixe accessible ?

Le programme produit trois réponses de nature différente.

1. Un calcul exact sur de petits graphes, pour établir si la latitude géographique crée une valeur et à quel coût elle disparaît.
2. Une validation rétrospective des paiements observés et de leur dépendance, si un dénominateur d’exposition cohérent est disponible.
3. Une comparaison contrefactuelle de procédures de tarification et de zonage sous hypothèses de demande et de risque. Elle détermine comment se répartissent les gains, les charges et les sorties.

### 1.1. Critère et cible principale

Le facteur d’actualisation annuel est $\delta$, l’horizon $T$, le résultat monétaire de la période $t$ avant le coût territorial est $R_{t+1}(0)$, et $D_t$ indique une nouvelle carte après la date initiale. Pour un plan $\pi$, poser $W^\pi=\sum_{t=0}^{T-1}\delta^t R^\pi_{t+1}(0)$ et $M^\pi=\sum_t\delta^t D_t^\pi$. Le coût unitaire de révision est $c$. Le critère de préengagement vaut

\[
 J_c(\pi)=\mathbb E[W^\pi-cM^\pi]
 -\lambda\,\mathrm{ES}_\alpha(-W^\pi+cM^\pi).
\]

L’ES est la TVaR intégrée de la perte nette. Un $J_c$ élevé est préféré. L’effet principal est la différence **DIRECT-D moins DIRECT-F**, mesurée une fois les procédures gelées. DIRECT-F fixe sa carte initiale et réoptimise ses prix. DIRECT-D autorise aussi de nouvelles cartes. Les deux utilisent la recherche directe de la section 7. Leurs valeurs empiriques ne sont pas les optima de l’ensemble économique.

Pour une réplication $s$, une banque d’évaluation de trajectoires distincte de la sélection, une méthode $m$ et un régime $e$, appeler $\widehat J_{mse}$ le score calculé sur toutes ses trajectoires. Soit $P_{\rm ref}>0$ la somme actualisée des budgets annuels de devis du scénario de référence, figée sur les entrées de développement et commune aux méthodes. Si les budgets futurs sont aléatoires, utiliser l’espérance estimée une fois sur une banque de référence indépendante et conserver sa valeur.

\[
 \widehat\Delta_e=\frac{10^4}{P_{\rm ref}}\,
 \frac{1}{5}\sum_{s=1}^5
   \big(\widehat J_{\mathrm{DIRECT-D},s,e}-
       \widehat J_{\mathrm{DIRECT-F},s,e}\big).
\]

Un point de base représente un dix-millième de cette référence. Calculer séparément les écarts de moyenne et d’ES, le volume, la charge attendue couverte, la dépense territoriale, le nombre de révisions et le temps. Conserver les cinq valeurs individuelles. La TVaR d’un mélange de cinq politiques relève d’un autre objectif.

### 1.2. Valeurs proposées et règles de gel

| Paramètre | Référence de développement | Sensibilité ou justification |
|---|---|---|
| Réplications | **101, 202, 303, 404, 505** | Cinq graines maîtresses au total. Le pilote réutilise un sous-ensemble avec des flux dédiés |
| Horizon | 3 périodes dans l’application, 2–3 dates dans les arbres | Comparer 1 et 5 sous simulation. Ne pas prétendre avoir cinq années de confirmation observée |
| Actualisation | $\delta=0.97$ | Héritage comparatif de V13. Tester 1 |
| Risque | $\alpha=0.95$, $\lambda=0.75$ | Référence historique. Tester 0,90 et 0,975 pour le niveau, puis 0, 0,25 et 1,5 pour le poids |
| Coût de carte | 1 point de base de primes **annuelles** de référence par révision | Paramètre de scénario. Grille 0, 0,25, 1, 4, 16. Convertir en monnaie avant actualisation |
| Coût de prix | $k_P=0.01$ fois le prix annuel moyen de référence par unité et par unité de variation logarithmique | Facteurs 0, 0,5, 1, 2, 4. Ne pas le présenter comme coût observé |
| Demande | Pénétration de référence 0,50 et élasticité absolue 0,30 | Scénarios de pénétration 0,20 et 0,80. Élasticités 0, 0,10, 0,30, 0,60 et 1 |
| Planchers | 98 % du volume total et 95 % du volume du quintile à haut risque | Tester 100 %, et un plancher de 98 % de la charge attendue couverte |
| Prix | Écart maximal de ±20 % autour de la référence cellule par cellule | Tester 10 % et 30 %. Ces bandes sont des hypothèses de simulation |
| Carte | Au plus 12 blocs pour l’application par comté, au moins 1 % du volume de référence par bloc | Comparer 6 et 18 blocs, 0,5 % et 2 %. Vérifier la faisabilité avant de verrouiller |
| Importance pratique | 1 point de base du cumul de référence, valeur illustrative | Fixer avant confirmation et donner aussi le niveau monétaire et les résultats continus |

Pour le scénario central, définir $P_{\rm ann}=P_{\rm ref}/\sum_{t=0}^{T-1}\delta^t$ et $c=10^{-4}P_{\rm ann}$. Ne pas confondre les points de base du paramètre d’entrée et ceux du score de sortie. Les données réelles disponibles ne suffisent pas à identifier tous ces paramètres. Publier les sensibilités où la conclusion change.

## 2. Migration depuis V13

**Conserver l’archive intacte.** Créer un paquet neuf et un lecteur de comparaison dans `legacy/`. La V13 contient plusieurs définitions successives des fonctions et des alias qui capturent des versions anciennes. Le JSON livré porte un identifiant V12.1. Ne pas importer le script monolithique comme bibliothèque de calcul de référence.

| Composante historique | Réemploi autorisé après test | Ce qui change |
|---|---|---|
| `empirical_tvar_np`, ligne 4323 | Intégrale empirique à masses égales | Élargir aux poids inégaux et aux atomes. Une seule définition alignée avec la VaR |
| `ZoningEnvironment.step`, ligne 2990 | Ordre général observation, décision, réalisation | Refaire les assiettes de prime et perte. Le volume acquis doit être identifiable |
| `train_agent`, ligne 4404 | Continuation gelée et candidats par étapes | Toutes les fenêtres admissibles, apprentissage normalisé, vérification des mises à jour |
| `build_policy_path`, ligne 4461 | Accélération de règles réellement déterministes | Interdire la réutilisation d’un chemin lorsque les pertes, la demande ou le cumul modifient une action ultérieure |
| `partition_admissible`, ligne 1635 | Logique de connexité de base | Supprimer les clés fondées sur l’adresse mémoire. Double vérification des actions matérialisées |
| `generate_geographic_candidates`, ligne 4900 | Idées de filtrage et calcul des points d’articulation | Quotas par famille, journal des refus, aucune troncature silencieuse |
| `write_signature_tables`, lignes 3523 et suivantes | Lecture et reproduction des huit CSV existants | Agrégation selon la cible, identifiant de cellule, pas de calcul secondaire dans un notebook |
| `run_v13_preference_sensitivity`, ligne 5230 | Comparaison historique à réseau gelé | Distinguer nouvelle facture, nouveau sélecteur et réoptimisation complète |

**Tests d’acceptation du lecteur historique.** Reconstituer les quatre scores groupés de 7,381691, 7,461521, 7,464121 et 7,359901 millions, dans l’ordre Static, Mean DQN, QR Mean et Tail-QR. Contrôler 4 000 retours, 40 000 pas dont 20 000 historiques, 96 zones, 45 cellules et 100 identifiants communs aux plages sélection/test de la configuration archivée. Vérifier à chemins fixes $\Delta J=-104.220$ milliers pour Tail-QR moins QR Mean et $-77.947$ après suppression du seul coût de prix. Utiliser les chiffres arrondis seulement comme contrôle lisible et les valeurs brutes du rapport pour les tests à haute précision. Ne jamais intégrer ces trajectoires à la campagne nouvelle. Le lecteur ne relance aucun des dix entraînements historiques.

## 3. Architecture, exécution et provenance

### 3.1. Arborescence à créer

```text
zoning/
  pyproject.toml
  README.md
  CITATION.cff
  environment/
    cpu.lock
    cuda.lock
    system_requirements.md
  configs/
    exact.yaml
    development.yaml
    confirmation.yaml
    legacy_replay.yaml
  src/zoning/
    __main__.py
    cli.py
    config.py
    provenance.py
    streams.py
    progress.py
    data/
      registry.py
      nfip.py
      geography.py
      exposure.py
      leakage.py
    risk/
      credibility.py
      marginal.py
      events.py
      diagnostics.py
    economy/
      demand.py
      accounts.py
      coverage.py
      feasibility.py
    spatial/
      partitions.py
      moves.py
      prices.py
      signatures.py
    exact/
      rational.py
      enumerate_plans.py
      augmented_dp.py
      tail_bounds.py
    policies/
      fixed.py
      periodic.py
      direct.py
      distributional.py
    simulation/
      reference.py
      tensor.py
      rollout.py
      scenario_bank.py
    analysis/
      es.py
      attribution.py
      precision.py
      sensitivity.py
    publish/
      figures.py
      tables.py
      trace.py
  tests/
    unit/
    property/
    integration/
    regression/
  legacy/
    replay_csv.py
  runs/<run_id>/
    plan.json
    manifest.json
    logs/
    snapshots/
    shards/
    metrics/
    figures/
    tables/
    release/
```

Le code de preuve et l’énumérateur indépendant utilisent uniquement des nombres rationnels et des types Python simples. L’économie de référence utilise NumPy float64. PyTorch devient le moteur prioritaire de simulation vectorisée, d’évaluation par lots et d’apprentissage. Les routines de lecture de données, les tests de connexité et les calculs rationnels restent sur CPU. Les sorties de publication lisent les fichiers figés et ne relancent aucune simulation.

### 3.2. Interface cible sous Windows PowerShell 5.1

Créer un environnement isolé, sans modifier l’installation Anaconda de travail. Choisir la paire Python–PyTorch à partir du diagnostic local et des roues réellement installables, verrouiller les dépendances résolues. Un verrou CUDA comprend le pilote testé et la version de runtime PyTorch, avec un verrou CPU indépendant. Le script ci-dessous décrit l’ordre attendu **une fois le paquet construit**. Chaque opération doit produire un code de sortie fiable.

```powershell
$ErrorActionPreference = "Stop"
$PythonExe = Join-Path (Get-Location).Path ".venv\Scripts\python.exe"
function Invoke-ZoningStage {
    param([string[]]$Arguments)
    & $PythonExe -m zoning @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "Echec de la phase $($Arguments[0])"
    }
}
Invoke-ZoningStage -Arguments @("doctor", "--device", "auto")
Invoke-ZoningStage -Arguments @("legacy-check", "--config", "configs/legacy_replay.yaml")
Invoke-ZoningStage -Arguments @("selftest", "--config", "configs/exact.yaml")
Invoke-ZoningStage -Arguments @("exact", "--config", "configs/exact.yaml")
Invoke-ZoningStage -Arguments @("data-audit", "--config", "configs/development.yaml")
Invoke-ZoningStage -Arguments @("prepare", "--config", "configs/development.yaml")
Invoke-ZoningStage -Arguments @("pilot", "--config", "configs/development.yaml")
Invoke-ZoningStage -Arguments @("validate", "--config", "configs/development.yaml")
Invoke-ZoningStage -Arguments @("freeze", "--config", "configs/confirmation.yaml")
```

Après gel, `freeze` écrit l’identifiant du plan et le registre des méthodes. Lancer `confirm --plan runs/<run_id>/plan.json`, puis `audit --run <run_id>` et `publish --run <run_id>`. Prévoir `resume --run <run_id>`, `status --run <run_id>` et `rebuild --run <run_id> --offline`. Une relance automatique ne peut modifier ni les modèles ni le plan. Le mode `--dry-run` doit donner le nombre exact de tâches, les volumes, la mémoire estimée et les coûts mesurés sur pilote avant de lancer les calculs.

### 3.3. Manifeste immuable

- **Code.** Révision Git, état de travail, empreinte du correctif local, empreinte de chaque configuration résolue, versions de Python, PyTorch, CUDA, pilote, GEOS, PROJ et BLAS. Verrouiller aussi les polices et le moteur LaTeX.
- **Sources.** Identifiant du jeu, version et dictionnaire, date de téléchargement UTC, date de référence, licence, empreinte du fichier, taille, nombre de lignes, filtres, exclusions et géographie.
- **Étude.** Population, horizon, méthodes, budgets, classes d’actions, règles de classement, cas d’échec, paramètres, contraste principal, définition des queues, précision exigée, cinq graines et sous-flux.
- **Exécution.** Heure, matériel, mémoire maximale, compilation éventuelle, nombre de transferts, code de sortie, profil du pilote et économies réellement mesurées. Aucun chemin absolu dépendant de l’auteur dans les fichiers publics.

Identifiant de tâche calculé sur la configuration scientifique canonique, la version de code et les sources. Identifiant d’exécution distinct pour le matériel et la date. Les fichiers sont écrits dans un nom temporaire, fermés, validés, puis renommés atomiquement. Un dossier de confirmation existant ne peut pas être écrasé.

## 4. Données et loi des pertes

### 4.1. Source principale proposée

Utiliser [OpenFEMA Policies](https://catalog.data.gov/dataset/fima-nfip-redacted-policies-openfema) et [OpenFEMA Claims](https://catalog.data.gov/dataset/fima-nfip-redacted-claims-openfema). Lire la [FAQ NFIP](https://agents.floodsmart.gov/flood-maps-and-data/faqs-about-nfip-data). Les catalogues indiquent des volumes importants de transactions. Ne pas charger l’intégralité du fichier brut en mémoire graphique. Le schéma actif doit être récupéré et figé avant de coder les noms de champs. Les noms ci-dessous désignent des colonnes internes.

| Fichier canonique | Clé et colonnes | Contrôle obligatoire |
|---|---|---|
| `policies.parquet` | Identifiant technique source, comté texte, prise d’effet, fin effective, statut, unités, garantie bâtiment, franchise et prime si interprétable | Transactions, avenants, annulations, multiplicité et garanties compatibles. Une ligne ne vaut pas nécessairement un contrat |
| `claims.parquet` | Clé technique, comté, date de perte, indemnité bâtiment, événement s’il existe, date de disponibilité si connue | Éviter les doublons de transaction. Distinguer absence de paiement, paiement nul et donnée manquante |
| `panel.parquet` | Comté × année × segment de garantie, années-contrats, paiements, événements, exposition en vigueur, covariables datées | Sommes rapprochées des totaux sources. Ne pas construire de lien artificiel police–sinistre |
| `nodes.parquet` et `edges.parquet` | Code géographique stable, millésime, composante, voisins et mesure de contact | Graphe symétrique sans boucle, cardinalités, changements de frontières et unités exclues |
| `asof.parquet` | Variable, période mesurée, première date disponible, transformation, source et bloc | Aucune variable indisponible à la date de devis. Distinguer date du sinistre et publication |
| `events.parquet` | Identifiant physique ou regroupement reconstruit, début, fin, régions, masse de paiements | Un événement traversant une coupure ne doit pas servir simultanément à l’ajustement et à la validation |

Choix prospectif du Texas, comtés, bâtiment résidentiel sur un support commun aux deux fichiers. Avant lecture des scores, définir l’occupation et les garanties comparables, l’année de dollars constants, le traitement des changements de franchise et des procédures de régularisation. Utiliser une extraction en flux par DuckDB ou PyArrow, filtrer sur les champs nécessaires et stocker les partitions locales par année. Journaliser les effectifs avant et après chaque filtre.

Pour un intervalle actif vérifié $[a_j,b_j)$ de $n_j$ unités et l’intervalle civil $Y_y$, l’exposition annuelle est
\[
 e_{jy}=n_j\,\frac{|[a_j,b_j)\cap Y_y|}{|Y_y|}.
\]
Les barres désignent un nombre de jours. Convertir d’abord les conventions de fin inclusive ou exclusive du dictionnaire. Tester année bissextile, annulation à effet immédiat, contrat chevauchant deux années, renouvellement adjacent, correction et ligne en double. Si les transactions ne permettent pas cette reconstruction, préférer des agrégats vérifiables ou suspendre la validation par année-contrat. N’utiliser la prime acquise que si le prorata est justifié, frais et taxes séparés. Une prime de police reproduite dans plusieurs transactions ne doit pas être additionnée plusieurs fois.

Les paiements datés par année de perte sont des montants constatés à la date d’extraction. Déflater avec la série [CPI-U du BLS](https://www.bls.gov/regions/mid-atlantic/data/consumerpriceindexhistorical_us_table.htm), moyenne annuelle nationale tous postes, base 2024 proposée, et publier une sensibilité nominale. L’indexation par année de perte est une convention lorsque la date de paiement manque. Ne pas appeler ces montants « coût ultime ». Contrôler développement des sinistres récents et recul disponible. Les zéros d’exposition avec paiements positifs sont placés en quarantaine puis rapprochés, jamais divisés par une petite constante.

### 4.2. Calendrier et géographie

| Bloc envisagé | Période | Usages autorisés |
|---|---|---|
| TRAIN | 2010–2016 | Modèles de base, normalisation, hyperparamètres initiaux, tous les départs de fenêtres de trois années 2010 à 2014 |
| DEV | 2017–2019 | Choix des structures de risque, complexité de recherche, test des contraintes, précision et mémoire |
| VAL | 2020–2021 | Validation prédictive annuelle et choix final sur banques simulées de trois ans, sans inventer une troisième année observée |
| CONF | 2022–2024 | Diagnostic rétrospectif des paiements, puis évaluation contrefactuelle indépendante. Aucun réglage |

Ce calendrier est une proposition conditionnelle aux versions et au recul de développement. Une année inutilisable ne peut être remplacée après comparaison des gains. Lors du gel, exporter les années réellement consommées et leur rôle. Simuler des trajectoires de trois ans dans une banque conditionnée aux informations de départ. Ne pas prendre les observations de confirmation comme innovations d’entraînement. Les versements futurs constatés dans une extraction récente ne sont pas des variables disponibles en temps réel. En l’absence d’archives datées, signaler « rétrospectif » et proscrire la qualification de prévision opérationnelle en temps réel.

Pour la contiguïté, construire le graphe principal sur frontières terrestres de longueur positive, dans une projection métrique, avec images géométriques versionnées. Comparer à la [liste des comtés adjacents du Census Bureau](https://www.census.gov/geographies/reference-files/2024/geo/county-adjacency.html) qui peut inclure des voisinages sur l’eau. Ne pas raccorder arbitrairement une composante isolée. Autoriser des blocs propres à chaque composante ou déclarer l’infaisabilité. Si l’on retient un seul millésime de géographie, décrire la population constante et documenter les correspondances historiques.

**Critères de disponibilité.** Rejeter une jointure à plusieurs correspondances non documentée. Réconcilier les totaux de jours et de paiements au niveau des enregistrements convertis, puis expliquer chaque différence avec les agrégats publics. Proposition à geler sur DEV, au moins 99 % des montants et 99 % des unités-années du périmètre défini doivent trouver une géographie exploitable. Un échec produit une fiche d’écart, pas un remplacement silencieux. Sans source exploitable, basculer explicitement vers le scénario français semi-synthétique, informer le registre des revendications et changer T2/F2. Aucun jeu de résultats économiques ne commande ce choix.

### 4.3. Trois références de risque et une falsification

**R0, crédibilité.** Pour la cellule $i$, noter $A_i$ le montant observé en apprentissage, $E_i$ les années-contrats et $\bar m=\sum_i A_i/\sum_i E_i$. Utiliser $\hat m_i=(A_i+\xi\bar m)/(E_i+\xi)$ pour $\xi>0$ en années-contrats, réglé par validation chronologique interne. Estimer séparément la dispersion par blocs. Le paramètre de retrait n’est pas une estimation automatique d’une variance bayésienne.

**R1, fréquence et sévérité spatiales.** Ajuster les comptes de sinistres positifs par loi de Poisson ou binomiale négative avec offset $\log e_{it}$ pour $e_{it}>0$. Ajuster les montants positifs par Gamma à lien logarithmique ou lognormale avec correction de retransformation. Corriger la composition des garanties et des franchises lorsque ces champs sont fiables. Effets de comté lissés par $\rho\sum_{(i,j)\in E}(u_i-u_j)^2$, avec contrainte de centrage par composante et traitement séparé des cellules isolées. Les poids de lissage sont réglés sur apprentissage et développement seulement. Vérifier que la moyenne agrégée du générateur correspond aux paiements estimés à garanties constantes.

**R2, événements communs.** Identifier les événements par identifiant documenté. Sinon, proposer des épisodes selon dates de perte consécutives, voisinage et fenêtre temporelle de 3 jours, puis sensibilité 1 et 7 jours. Limiter les chaînes excessivement longues et publier la distribution des durées. Une grappe reconstruite n’est pas une catastrophe officiellement observée. Estimer une composante ordinaire et une composante événementielle sur des ensembles de paiements disjoints. Simuler le nombre d’événements, des empreintes multicomtés et une intensité commune positive, avec coûts locaux résiduels. Rééchantillonner une empreinte entière de TRAIN ou utiliser un modèle factoriel ajusté sur ce bloc. Ne pas ajouter à un modèle déjà calibré sur tous les paiements une seconde fois les pertes majeures.

Un signal de début de saison est généré avant l’offre. En simulation mécaniste, utiliser deux régimes persistants avec probabilité de maintien de 0,8 et une observation correcte avec probabilité 0,75. Tester signal non informatif et signal parfait. En application, le signal doit être une fonction vérifiable de variables retardées disponibles ou rester explicitement simulé. Une région traversée par l’événement réalisé n’est jamais connue à la date de la décision. Les chocs de fréquence, d’intensité et de concentration sont des stress stylisés, sans attribution climatique causale.

**Falsification.** Dans des banques de pertes potentielles de même régime, permuter indépendamment pour chaque cellule les identifiants de trajectoires **complètes**. Cette procédure préserve la marginale empirique de chaque cellule et sa série temporelle interne, en désynchronisant les cellules. Conserver l’ordre des dates et conditionner sur le même chemin de signaux si celui-ci change les marges. Vérifier les égalités avant tarification, puis comparer les deux sommes. La demande peut rompre l’égalité des distributions assurées après intervention.

**Mesures pour T2.** Rapport paiements observés sur prédits, erreur absolue de coût par exposition pondérée, déviance de fréquence, perte quantile aux niveaux 0,5 et 0,9, co-excès par distance, nombre de cellules touchées par épisode et erreur sur les agrégats annuels. Définir les seuils locaux des co-excès sur TRAIN. Pour des indicatrices $I_i$ de franchissement, estimer $\sum I_iI_j/\sum I_i$ sur les paires orientées de la classe de distance. Dénominateur nul donne `NA`. Publier support, asymétrie et nombres d’événements. Une courte série de sommes annuelles ne permet pas de confirmer la calibration d’une TVaR à 97,5 %.

## 5. Contrat économique et spatial

### 5.1. Une seule chronologie

1. Observer les données disponibles, le prix hérité, la carte, le stock admissible et le résultat antérieur.
2. Produire des couples carte–prix sans lire la perte future. Valider chaque couple.
3. Calculer la quantité achetée, puis la prime sur cette quantité.
4. Appliquer le choc physique commun aux unités couvertes. Déduire les frais une seule fois.
5. Mettre à jour le cumul et les variables accessibles au décideur suivant. Enregistrer les deux assiettes.

Pour un prix proposé $r_i$, un prix externe $b_i>0$, une quantité assurée de référence $w_i>0$ et un taux de pénétration hypothétique $0<\theta_i<1$, prendre $N_i=w_i/\theta_i$, $a_i=\log[\theta_i/(1-\theta_i)]$ et $\eta_i=\varepsilon_i/(1-\theta_i)$ pour une élasticité absolue de référence $\varepsilon_i$. La quantité est $Q_i=N_i/(1+\exp[-a_i+\eta_i\log(r_i/b_i)])$. Exiger $Q_i(b_i)=w_i$. Ce paramétrage sépare le volume observé de la taille de marché supposée. Dans la référence stylisée, construire $b_i$ à partir d’une indication de coût et d’un chargement de 8 % testé à 0 et 15 %. Ce n’est pas une prime NFIP reconstituée.

Le budget des offres est $\sum_i w_ir_i=\sum_i w_i b_i$. Les encaissements sont $\sum_i Q_ir_i$. Les charges proportionnelles sont $\sum_i Q_iX_i$ où $X_i$ est la perte potentielle unitaire. Pour la variante micro, tirer une acceptation par unité éligible avec un uniforme commun entre politiques, puis sommer prix et pertes sur ce même masque. Vérifier les budgets et planchers attendus avant tirage. Comptabiliser séparément les violations réalisées. La variante micro nécessite des unités entières et une règle documentée de construction d’un marché artificiel.

Pour les renouvellements, séparer masse en place et masse de prospects, appliquer deux probabilités et additionner les deux flux acceptés. Chaque client ne peut compter qu’une fois. Fixer les paramètres avant le test. Le prix tardif n’est jamais appliqué rétroactivement à un contrat déjà payé.

### 5.2. Contraintes, coûts et signature des décisions

- Mesurer l’ajustement par $k_P\sum_i w_i|\log(r_i/r_i^{\rm prev})|$. Prendre pour chaque cellule un prix antérieur connu et commun aux méthodes. Déclarer explicitement la convention des nouveaux entrants.
- Étiqueter les blocs par ordre de leur plus petit code géographique puis convertir en vecteur canonique. Le coût fixe dépend du changement du vecteur, avec $D_0=0$. En complément, mesurer la proportion pondérée d’arêtes dont l’appartenance à la frontière bascule. Pas de matrice dense à $n^2$ sur le cas communal.
- Vérifier prix positifs, budget, volume total, groupe exposé, et, dans l’ablation dédiée, l’indice $\sum_i Q_i\mu_i/\sum_i w_i\mu_i$ pour $\mu_i$ coût attendu de référence gelé. Un dénominateur nul donne `UNDEFINED`. L’application principale ne dispose pas d’une population non assurée observée.
- Pour chaque bloc, intersecter les bornes individuelles. Une intersection vide invalide la carte. Vérifier que le budget tombe dans l’intervalle défini par les sommes pondérées des bornes. Projeter les prix bruts par moindres carrés pondérés sous borne et budget, par recherche d’un multiplicateur scalaire puis écrêtage. Les planchers logistiques doivent être revérifiés après projection. En cas d’échec, rejeter ce prix. Ne pas conclure que toute la carte est infaisable sans preuve.
- Le portefeuille fixe doit avoir une action aux dates futures. Restreindre les cartes initiales aux cartes structurellement valides sur le support déclaré. Pour toute règle en production, prévoir une action de secours faisable fondée sur le même état observable et enregistrer chaque recours. Si aucune action n’est valide, aucune trajectoire ne doit disparaître de l’échantillon.

### 5.3. Production du menu

Générer KEEP, SPLIT par bipartition connexe, MERGE sur blocs adjacents et SHIFT sur sommets frontaliers qui ne déconnectent pas la source. Pour SPLIT, respecter $K_{\max}$ avant et après matérialisation. Pour SHIFT, interdire source vide, perte de connexité et dépassement des bornes. Les petits cas énumèrent aussi toutes les cartes directement accessibles sans restriction d’un seul mouvement. Cela permet de mesurer le coût de la restriction locale.

Sur le grand cas, menu initial de 24 cartes, soit un maintien, sept divisions, six fusions et dix déplacements si disponibles. Réattribuer les places inutilisées par score et ordre canonique. Produire jusqu’à huit prix par carte incluant indication projetée, prix antérieur projeté, déplacement selon coût moyen, déplacement selon contribution aux pertes extrêmes et variantes de sens et d’amplitude. Conserver le maintien faisable en priorité. Tester 12/24/48 cartes et 4/8/16 tarifs. Une variante élargie conserve explicitement les anciens candidats pour mesurer la monotonie de l’optimum sur ensembles emboîtés.

Recalculer l’action retenue en mode matérialisé. La clé de cache inclut empreintes du graphe, du millésime, de l’exposition, des contraintes et de la configuration, vecteur canonique de partition, prix hérités et toute autre variable lue par la fonction. Séparer topologie pure et admissibilité économique. Comparer les résultats dans les deux ordres d’activation des caches. Exporter propositions brutes, doublons, refus par motif et survivants de chaque famille.

## 6. Références mathématiques et vérification indépendante

### 6.1. TVaR générale, y compris les atomes

La fonction ci-dessous spécifie le calcul CPU indépendant. Une version GPU doit être comparée à cette fonction sur mesures à masses différentes. Les états de bénéfice négatif comme positif sont permis. Introduire les poids seulement après vérification de leur somme.

```python
import numpy as np

def empirical_es(loss, probability, alpha):
    y = np.asarray(loss, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    if y.ndim != 1 or y.shape != p.shape or not len(y):
        raise ValueError("invalid shape")
    if not (0 < alpha < 1 and np.isfinite(y).all()
            and np.isfinite(p).all() and (p >= 0).all()):
        raise ValueError("invalid support")
    if abs(p.sum() - 1.0) > 1e-12:
        raise ValueError("invalid mass")
    order = np.argsort(-y, kind="stable")
    p = p[order] / p.sum()
    before = np.r_[0.0, np.cumsum(p[:-1])]
    mass = np.minimum(p, np.maximum(0.0, (1.0-alpha) - before))
    return float(np.dot(mass, y[order]) / (1.0-alpha))
```

Pour une attribution par composante, partager la masse résiduelle au seuil au prorata des probabilités des ex æquo. La TVaR reste identique, la répartition des composantes devient indépendante de l’ordre des lignes. Calculer la VaR par inverse généralisé, rang $\lceil n\alpha\rceil$ pour poids égaux. Tester les mêmes cas par minimisation sur les seuils du support et, sur petits problèmes, par programmation linéaire de la loi de queue.

### 6.2. Deux voies de calcul du préengagement

**Voie A.** Énumérer les partitions connexes par séquences d’étiquettes canoniques, puis les prix d’une grille finie sous budget. Construire les choix aux nœuds d’information. Énumérer les plans complets non anticipatifs. Calculer les profits de chaque feuille, puis trier les pertes et intégrer exactement les fractions avec `fractions.Fraction` pour les tests rationnels. Une demande logistique évaluée en double précision ne justifie pas le mot « rationnel ».

**Voie B.** Construire indépendamment l’ensemble des pertes terminales accessibles. Pour chaque seuil $b$ de cet ensemble, maximiser par récurrence l’espérance de $u_b(w)=w-\lambda b-\lambda[-w-b]_+/(1-\alpha)$ sur le cumul actualisé $w$. Une fonction par nœud d’information optimise une action commune avant de sommer les branches futures. Conserver la carte racine dans le cas fixe. Reconstituer la loi du plan choisi à la racine, recalculer directement $J$ et vérifier l’égalité. À $\lambda=0$, ignorer le seuil. Ne jamais utiliser un seuil optimal indépendant dans chaque sous-arbre.

Pour les microtests, les deux voies ne doivent pas partager la routine de TVaR, le générateur de plans ou la logique de calcul de l’objectif terminal. Contrôler séparément que les listes de couples faisables sont les mêmes. Des plans optimaux différents sont acceptables en cas d’égalité démontrée. Archiver les départages.

### 6.3. Cas numériques imposés

| Test | Construction | Réponse attendue |
|---|---|---|
| ATOM | Pertes 0, 10, 30 de poids 0,90, 0,08, 0,02 à 95 % | VaR 10 et ES 18 |
| SIGN | Résultat constant positif 100, $\lambda=0.75$ | ES adverse −100 et $J=175$ |
| BOOK | 100 contrats à 108, charge 100, puis 80 acceptés | Marges 800 puis 640. Toute réponse 2 800 est un échec |
| BASE | Base 100 puis 110, relativité constante | Variation logarithmique $\log(1.1)$ |
| OFF | Demande inélastique, poids égaux aux quantités, devis commun, frais nuls | Même résultat à chaque feuille pour toute décision |
| SPACE | Chemin 1–2–3, deux blocs, extrémité chaude équiprobable, voir ci-dessous | Gain exact $[9/8-c]_+$ |
| SWITCH | Deux profits 1 et 3, mouvements 0 et 1, probabilités égales, $\alpha=0.5,\lambda=1$, fixe nul | Changement de pente à 2, seuil $10/3$ |
| DEP | Deux sinistres de Bernoulli 0,05, indépendants puis identiques | ES de la somme 1,05 puis 2 à 95 % |
| CACHE | Même partition avec plus petit bloc de poids 9, seuils 8 puis 10 puis 8 | Faisable, refusée, faisable |
| SUPPORT | Deux historiques indiscernables avant action, chocs futurs différents | Même action au nœud, même loi de sélection |
| ZERO | Aucun mouvement possible et au moins un plan fixe | Écart nul, convention de seuil zéro |
| EMPTY | Aucune carte possible avec seuil strict | Statut infaisable, aucune substitution par zéro |

**Paramètres SPACE.** Trois poids de 4, demande $4-x_i$, prix $10+x_i$, somme des écarts nulle. Écart de la cellule isolée $u\in\{-1,-0.75,\ldots,1\}$, autres écarts $-u/2$. L’extrémité annoncée subit une charge unitaire de 16 avec probabilité $1/20$ et de $10-6/19$ sinon. Ailleurs la charge est 10. $\alpha=0.95,\lambda=1$. Une carte librement choisie avant le signal. Une révision potentielle après le signal. Deux cartes, neuf prix et deux signaux donnent $2\times18^2=648$ plans mobiles et $2\times9^2=162$ plans fixes avant suppression des égalités économiques. L’énumération rationnelle réalisée lors de la préparation de ce plan donne $V_F=-177/8$ et $V_D(0)=-21$, $V_D(1)=-22$, $V_D(9/8)=V_D(5/4)=V_D(8)=-177/8$.

**Test du certificat.** Calculer les scores par projection pondérée et reconstructibles par optimisation quadratique. Sélectionner les deux plans témoins fixe et mobile, vérifier $\max_H W_c\le\min_{H^c}W_c$ sur toutes les feuilles, puis comparer les bornes au résultat de A. Si l’ordre échoue, calculer les valeurs réelles des témoins, encadrer le gain et vérifier que l’oracle reste dans l’intervalle. Ne jamais marquer un majorant seul comme une valeur optimale.

**Test du seuil.** Pour chaque plan mobile, la valeur est le minimum des fonctions affines déterminées par les probabilités extrêmes de queue. Sur micro-arbres rationnels, énumérer les sommets en saturant toutes les coordonnées sauf une et résoudre les rapports du théorème 2. Vérifier par recherche monotone sur le coût et recalcul des classements. À grande échelle, une courbe de performance d’une heuristique réoptimisée peut être non monotone. Ne pas y appliquer une dichotomie sans justification.


## 7. Comparateurs et optimisation

### 7.1. Politiques obligatoires

| Code | Carte | Prix et objectif | Effet isolé |
|---|---|---|---|
| ADMIN-IND | Carte administrative ou groupement de départ faisable | Indication annuelle projetée | Référence descriptive |
| FIX-PRICE | Même carte que ADMIN-IND | Recherche directe de prix sur trois périodes | Gain de prix sur une carte donnée |
| DIRECT-F | Choix à la racine, puis carte bloquée | Prix adaptatifs, critère complet | Meilleure procédure fixe de référence sous budget |
| ANNUAL | Reclassification annuelle, même contrainte de contiguïté | Regroupement selon risque estimé, prix projetés, frais débités | Objection R3 sur la simplicité |
| MYOPIC-NET | Nouvelle carte autorisée | Critère sur une période, frais courants inclus | Valeur de la planification |
| DIRECT-MEAN | Mobile | Même recherche que DIRECT-D avec poids de queue nul à la construction | Apport de la sensibilité de queue |
| DIRECT-D | Mobile | Recherche directe sur rendements complets | Comparaison principale avec DIRECT-F |
| EXACT-F, EXACT-D | Toutes les cartes du domaine fini spécifié | Tous les prix admissibles de la grille | Gain accessible sur petits problèmes |
| SCALAR, QR-MEAN, QR-TAIL | Même menu de cartes et de prix pour les trois | Évaluateur scalaire ou quantile et classement local distinct | Comparaison algorithmique en expérience secondaire |

**Référence annuelle.** Construire par fusion adjacente une classification à faible dispersion pondérée des coûts de risque, respecter le volume minimal, puis améliorer localement les frontières. Répéter chaque année selon les seules données disponibles. Prévoir une version de même carte initiale et une version libre. Créditer l’annuel des mêmes prévisions de risque. S’il enfreint une contrainte, rechercher le meilleur candidat faisable du même menu ou journaliser l’échec.

**Deux comparaisons géographiques.** DIRECT-D contre DIRECT-F autorise deux cartes initiales optimisées séparément. Une seconde paire impose exactement la même carte racine, choisie par DIRECT-F sur sélection, puis ouvre ou ferme le droit de révision. La première mesure la flexibilité totale, la seconde l’effet du droit futur à départ commun. Les deux utilisent les mêmes dates d’information.

### 7.2. Recherche directe implémentable

Un plan contingent n’optimise jamais un chemin futur déjà connu. Pour la grande application, définir avant la recherche une famille compacte de règles de décision, chacune capable d’agir sur un état inédit.

1. À chaque date, générer le menu faisable. Pour chaque candidat calculer, sur une banque interne indépendante conditionnée à l’état, l’espérance de marge, la perte de queue estimée, le coût de prix, la mobilité, la variation de volume à haut risque et une mesure de concentration des paiements. Pour des volumes déterministes, mutualiser les vecteurs de chocs entre les actions. La banque de diagnostic ne doit contenir aucune innovation du futur réalisé.
2. Normaliser ces six statistiques selon TRAIN, orienter chaque effet, puis classer par combinaison linéaire à coefficients bornés avec interaction au temps restant et au cumul disponible. Inclure un coefficient du coût de révision et distinguer le signal disponible du régime caché. Faire varier les poids d’une règle, pas les actions feuille par feuille. Les coefficients sont communs aux états. Des caractéristiques indisponibles avant décision sont interdites.
3. Partir d’un jeu de règles déterministes incluant maintien, marge, queue et note myope. Ajouter des propositions bornées, par exemple 32 vecteurs initiaux puis 3 vagues de 16 mutations autour des meilleurs par recherche directe. Normaliser les vecteurs pour éviter des doublons d’échelle. Départager par signature canonique. Pour DIRECT-F, masquer les révisions après la racine. DIRECT-D peut retenir une règle qui conserve sa carte.
4. Évaluer chaque règle sur une banque SEARCH de trajectoires entières, calculer $J_c$ à la racine et conserver une liste courte de huit règles distinctes. Sur une banque SELECT disjointe, réévaluer les huit règles et en choisir une. Geler les coefficients, transformations, états de référence et règle de départage. Publier le nombre de règles réellement distinctes et la fréquence de décisions identiques.
5. Les simulations internes d’une règle doivent devenir une fonction reproductible des informations disponibles. Utiliser une table fixe d’innovations d’intégration indépendante des réalisations externes, dont la transformation dépend uniquement du nœud observé. Une même histoire reçoit ainsi la même action, quel que soit le numéro de future trajectoire.

La recherche directe optimise une famille paramétrée sur échantillon. Elle n’est pas un solveur global. Les poids des statistiques du classement ne sont pas des flux monétaires supplémentaires. L’évaluation débite les coûts une seule fois.

**Budget de départ à profiler.** 80 propositions × 256 trajectoires complètes de recherche, puis 8 × 8 192 de sélection par méthode et graine. Les 256 trajectoires servent à filtrer grossièrement, avec seulement 6,4 observations effectives de queue à 97,5 %. Tester le risque d’élimination prématurée par doublement en DEV. Fixer un nombre de simulations internes par action, initialement 32 pour un classement approximatif. Compter aussi ces appels. Éviter la multiplication naïve de toute la banque par toutes les cartes en mutualisant à états identiques, en précalculant les pertes par cellule et en groupant les lots.

Comparer les méthodes selon deux plafonds séparés, nombre de transitions et temps total. Rapporter les résultats sans restriction additionnelle de budget des règles analytiques rapides. Ne pas facturer artificiellement aux méthodes simples les calculs qu’elles évitent. Ajouter un diagnostic UNION où la liste de DIRECT-D contient aussi le meilleur plan fixe disponible. Il garantit une inclusion sur le score de sélection seulement.

### 7.3. Apprentissage distributionnel secondaire

**Objectif de l’expérience.** Comprendre si l’évaluateur approxime mal la queue, si le classement local génère de mauvais candidats ou si le sélecteur les distingue mal. Un apprentissage utile au diagnostic peut rester en annexe s’il ne justifie pas son coût.

- Entrées normalisées sur TRAIN, horizon restant, signal observable, carte et prix hérités, participations, cumul, coûts et moments prévisionnels. Utiliser une représentation par cellule suivie d’une agrégation par territoire et d’une agrégation globale invariante aux étiquettes. Inclure les extrêmes, la dispersion et les covariances entre prix et risque. Tester des collisions avec les états de l’oracle. Ne pas qualifier une représentation compressée de suffisante sans démonstration.
- Réseau de départ, deux couches de largeur 128 à activation SiLU, tête scalaire par MSE et tête quantile de 201, 401 ou 801 sorties. AdamW, pas initial $2\times10^{-4}$, norme maximale de gradient 5, lot logique 128. Quatre étapes de continuation gelée, 2 000 transitions et 1 000 mises à jour visées par étape, démarrage après 512 transitions, réseau cible synchronisé toutes les 250 mises à jour. Ce sont des réglages DEV. Comptabiliser mises à jour réalisées et taux de saturation.
- Échantillonner tous les départs admissibles et les états de signal. Réinitialiser le tampon à chaque changement de continuation, ou conserver des cibles réévaluées et versionnées. L’exploration est limitée aux actions faisables. Un évaluateur sauvegardé indique sa continuation parente, sa version de normalisation et son nombre de transitions.
- Pour chaque transition non terminale, choisir l’action de continuation avec la règle gelée, puis calculer $y_k=\widetilde R+\delta\,\theta^-_k(s',a')$ avec retour monétaire divisé par une échelle positive fixée sur TRAIN. À la dernière date $y_k=\widetilde R$. Ne pas centrer les récompenses sans reconstruire exactement la somme des constantes ajoutées selon l’horizon.
- Pour le résidu $u=y_k-\theta_j$, utiliser la perte de Huber $H_\kappa(u)=u^2/2$ si $|u|\le\kappa$ et $\kappa(|u|-\kappa/2)$ sinon. Avec $\tau_j=(j-1/2)/N_q$, minimiser la moyenne sur le lot et les paires de $|\tau_j-\mathbf1_{\{u<0\}}|H_\kappa(u)/\kappa$. Tester $\kappa=0.01,0.1,1$ en unités normalisées et une référence de perte quantile non lissée. La valeur de $\kappa$ est distincte de la pente de demande du sous-modèle analytique.
- Mesurer taux de croisement avant tri, erreurs sur quantiles, biais de moyenne, biais d’ES, erreur de classement et perte de décision par rapport aux simulations indépendantes. Les têtes valent environ 5,025, 10,025 et 20,025 masses de queue à 97,5 %. Les atomes fractionnaires restent nécessaires.
- Journaliser les sorties non finies et interrompre la tâche avec données minimales de diagnostic. Interdire une correction silencieuse par `nan_to_num`. La tête scalaire Smooth L1 héritée reste une ablation et ne sert pas de référence de moyenne.

**Expérience factorielle demandée par R2.** Pour chaque taille de tête et graine, construire deux familles de quatre checkpoints, l’une par moyenne et l’autre par score de queue. Appliquer à chaque famille les deux sélecteurs sur trajectoires entières, moyenne et $J_c$. Procéder aussi à une sélection dans l’union des candidats. Ne pas compter les quatre combinaisons comme quatre entraînements indépendants. À $\lambda=0$ et sur **le même** évaluateur et menu, vérifier l’identité du classement moyen et du classement de queue. Des modèles réentraînés indépendamment n’ont pas à produire la même action.

À petit graphe, remplacer successivement la loi apprise par la loi exacte sous la même continuation, changer uniquement le sélecteur, puis lever le filtrage géographique. Ces interventions ne sont pas automatiquement additives. Pour une attribution additive, employer uniquement les classes emboîtées de la section 8.

## 8. Matrice des expériences et règles d’interprétation

| ID | Facteur modifié et contrôle | Mesures et sorties | Conclusion autorisée |
|---|---|---|---|
| E00 | Relecture V13, quatre coûts à décisions fixes | Écarts de moyenne et de $J$, bilan historique | Effet purement comptable |
| E01 | Arbres exacts avec demande éteinte, signal constant, signal mobile, planchers actifs, queue changeante | $V_F,V_D,c^\star$, bornes, faisabilité, F3/T3 | Valeur économique dans le domaine contrôlé |
| E02 | Même arbre complet, puis menu, puis candidats, puis politique sélectionnée | Décomposition du regret F4/T3 | Origine de la perte algorithmique |
| E03 | R0, R1, R2 et dépendance détruite à marges fixes | Prédiction et dépendance F2/T2 | Validité de la loi sur les grandeurs observées |
| E04 | ADMIN-IND, FIX-PRICE, ANNUAL, DIRECT-F, DIRECT-D et départ commun | Flux, prix, volumes, charge couverte F5/T4 | Canal prix, canal frontière et coût de maintien |
| E05 | Comparaison principale gelée avec MYOPIC-NET et DIRECT-MEAN | Moyenne, ES et $J$, cinq répétitions F6/T5 | Efficacité des procédures sous hypothèses données |
| E06 | Demande × coût de carte × dépendance | Grilles de gain et couverture F7/T6 | Régimes favorables ou défavorables, sans interpolation abusive |
| E07 | Prix, contraintes, topologie, coûts et modèles de sélection | Effets à plan gelé et après réoptimisation T6/annexe | Robustesse économique et géographique |
| E08 | 201/401/801, classement × sélection, MSE et perte quantile | Biais, décisions, erreur de sélection, temps et mémoire T6/annexe | Diagnostic de Tail-QR |
| E09 | Doublement du budget et de la banque, CPU/GPU, reprise à mi-parcours | Convergence numérique et traçabilité, T6/annexe | Sensibilité au calcul |

**Familles E01.** D’abord le témoin rationnel, puis des chemins à 3, 4 et 5 cellules et une grille 2 × 2, deux signaux et deux états d’événement. Tester $\alpha=0.90,0.95,0.975$, $c=0,1,9/8,5/4,8$ en unités du témoin lorsque pertinent, et demandes homogène, hétérogène et nulle. Construire ensuite un petit sous-ensemble à trois dates avec cumul réalisé. Les graphes de 6 à 8 cellules sont des extensions sous budget. Avant tout calcul, compter les plans par produit des nombres d’actions aux histoires réalisables, avec majoration si nécessaire. Au-delà du plafond de temps ou de mémoire figé en DEV, marquer la cellule `UNKNOWN`. Ne jamais présenter le meilleur plan obtenu pendant le délai comme exact.

**Décomposition E02.** À loi et critère identiques, pour des classes imbriquées, enregistrer $V_{\rm all}$, $V_{\rm menu}$, $V_{\rm pool}$ et $J_{\rm selected}$. En déduire
\[
 V_{\rm all}-J_{\rm selected}
 =(V_{\rm all}-V_{\rm menu})+
 (V_{\rm menu}-V_{\rm pool})+
 (V_{\rm pool}-J_{\rm selected}).
\]
Chaque terme est non négatif à l’erreur numérique près dans le domaine exact. Une valeur négative signale une modification de domaine, de loi ou de précision. La politique est choisie par SELECT puis évaluée sur la vraie loi finie. Pour séparer la marge et la queue, calculer aussi l’ES minimale et maximale parmi les plans admissibles dont la moyenne est à au plus 1 point de base du fixe et le volume à au plus 1 % de sa référence. Rapporter le nombre de plans et la sensibilité aux tolérances, y compris les ensembles vides.

**E06.** Cinq élasticités × cinq coûts × deux structures de dépendance donnent 50 cellules avant multiplication par méthode et graine. Comparer les deux procédures directes. Avec cinq graines cela représente 500 évaluations de procédure par mode de calcul. Ne pas ajouter en produit cartésien toutes les variantes secondaires. Exécuter un panneau à plans de contingence gelés quand cette notion est possible et un panneau réoptimisé. Si une règle relit un cumul net modifié, son comportement peut changer. Le statut « facture seule » impose alors d’utiliser les flux et mouvements enregistrés.

**E07.** Pour V13, utiliser les poids $(10^6,25000,50000,150000)$ multipliés séparément par 0, 0,5, 1, 2 et 4. La base unique et 16 perturbations donnent 17 configurations distinctes. Rejouer les quatre termes sur les flux historiques, puis reconstruire en DEV une variante où ils interviennent dans la sélection et la formation avec cinq graines maximum. Étiqueter cette variante « objectif pénalisé historique ». Recalculer les récompenses du tampon et les prix pour chaque entraînement. Elle ne sert pas de bilan de référence. Sur le nouveau modèle, réoptimiser séparément $k_P$ et $c$, croiser coût de prix et élasticité puis coût de carte et hétérogénéité spatiale. Enregistrer les écarts de débit, de rang et de nombre de mouvements. Ajouter le changement de règles de contiguïté, les seuils de masse et le contrôle de couverture pondérée par risque.

**Stress complémentaires.** Appliquer à politiques gelées une fréquence d’événements multipliée par 1,25, une sévérité multipliée par 1,25 et une plus forte concentration spatiale à moyenne normalisée. Définir cette dernière par une pondération accrue des cellules du quintile à haut risque et renormalisation de la somme espérée au volume de référence. Rapporter côte à côte le choc brut, le choc renormalisé et l’éventuelle réoptimisation. Un signal sans précision doit faire partie des contrôles avant d’attribuer un résultat à l’information.

**Si le budget est serré.** Réduire les variantes DEV redondantes à partir des profils de coût avant gel. Préserver E00–E06, les quatre coûts historiques, les trois résolutions quantiles au moins sur cas contrôlés, le test annuel et la vérification du déterminisme. Publier les expériences non lancées comme telles. Une méthode QR exclue du corps après validation conserve ses diagnostics en annexe. Un échec du réseau ne supprime pas le test économique.

## 9. Graines, précision statistique et comparaison

### 9.1. Séparation des sources de hasard

Le fichier de configuration accepte exactement la liste de cinq graines maîtresses choisie en section 1.2 ou un sous-ensemble pour les tests. Les flux d’innovations, d’apprentissage ou de bootstrap sont des sous-flux de ces répétitions, jamais des répétitions additionnelles. Aucune opération arithmétique du type « base + graine × constante + épisode » n’est autorisée pour identifier un flux.

Définir un registre versionné d’entiers distincts pour la phase, l’expérience, le groupe d’appariement, le composant aléatoire et la trajectoire. Les trajectoires d’un même bloc d’essai utilisent les mêmes innovations exogènes entre méthodes. Les poids initiaux, explorations et mises à jour utilisent un espace séparé. Pour l’appariement des stress, définir explicitement les facteurs partagés. Ne pas dériver les clés de `hash()` de Python.

```python
from numpy.random import Generator, PCG64DXSM, SeedSequence

ROOTS = (101, 202, 303, 404, 505)

def stream(root, phase, experiment, pairing, component, path, period):
    if root not in ROOTS:
        raise ValueError("unregistered replication")
    key = (phase, experiment, pairing, component, path, period)
    if any(type(x) is not int or not 0 <= x < 2**32 for x in key):
        raise ValueError("invalid substream key")
    return Generator(PCG64DXSM(SeedSequence(root, spawn_key=key)))
```

Pour la vitesse, générer les banques en blocs logiques de taille fixe et les stocker par tranche immuable. Le lot GPU peut ensuite être librement redécoupé sans modifier la suite d’innovations. Vérifier l’égalité des banques après permutation des méthodes et reprise. Pour les flux PyTorch, dériver les clés de générateurs avec un composant réservé et enregistrer tout état nécessaire. La même graine numérique sur deux bibliothèques ne garantit pas les mêmes variables aléatoires. Comparer CPU et GPU sur les **mêmes tenseurs d’entrée**.

Les phases FIT, SEARCH, SELECT, VAL, CONF et DIAGNOSTIC ont des codes distincts. Vérifier automatiquement les intersections de clés et les empreintes des innovations. Un partage intentionnel entre méthodes porte un identifiant commun. Une intersection sélection–confirmation, même entre deux répétitions différentes, bloque le calcul.

### 9.2. Profondeur de queue et précision

| Banque par répétition | Effectif initial proposé | Masse de queue à 95 % | Masse à 97,5 % |
|---|---:|---:|---:|
| Filtrage SEARCH | 256 | 12,8 | 6,4 |
| Sélection finale | 8 192 | 409,6 | 204,8 |
| Validation simulée | 16 384 | 819,2 | 409,6 |
| Confirmation centrale | 32 768 | 1 638,4 | 819,2 |
| Sensibilité secondaire | 8 192 | 409,6 | 204,8 |

Ces nombres sont des masses équivalentes, sans prétention au même nombre d’événements historiques indépendants. La banque centrale est dimensionnée sur DEV. Doubler successivement sa taille sur pilote jusqu’à 131 072 si nécessaire, avec règle de précision indépendante du signe du gain. Objectif proposé, demi-largeur Monte Carlo à 95 % au plus égale à 0,5 point de base pour le contraste principal. Figer la taille commune avant confirmation. Une précision insuffisante au budget fixé donne `IMPRECISE`. Ne pas poursuivre les simulations jusqu’à obtention du signe souhaité.

- **Simulation conditionnelle.** Pour chaque graine, rééchantillonner conjointement les indices de trajectoires complètes pour les deux méthodes, recalculer deux ES et deux scores, puis la moyenne des cinq contrastes à graines fixes. Utiliser 2 000 réplications de bootstrap via sous-flux, avec indices traités par lots. Ne jamais calculer l’ES de la différence à la place de la différence des ES.
- **Entraînement.** Présenter les cinq points, moyenne, médiane, étendue, signes et cinq estimations laissant une graine de côté. Ne pas présenter le bootstrap des cinq graines comme une garantie asymptotique. Un test exact bilatéral de signes avec cinq paires sans égalité ne peut pas produire une probabilité inférieure à $2/2^5=0.0625$ sous signes équiprobables indépendants.
- **Données.** Rééchantillonner des blocs d’événements ou des années lorsque l’hypothèse le permet, jamais les cellules d’une même inondation comme autant d’événements indépendants. Examiner l’exclusion successive des événements majeurs. Des scénarios simulés supplémentaires ne réduisent pas l’incertitude sur une loi mal identifiée.
- **Atomes et petites queues.** En cas de masse importante au quantile ou de seuil non unique, signaler la fragilité des intervalles percentile, tester plusieurs banques indépendantes issues des sous-flux et confronter aux lois exactes. Sur arbre connu, publier la valeur exacte sans intervalle artificiel.
- **Multiplicité.** Un seul contraste principal. Les familles de stress sont descriptives. Si des tests secondaires sont ajoutés avant gel, délimiter leurs familles et appliquer une correction adaptée. Un intervalle contenant zéro ne démontre ni égalité ni équivalence économique.


## 10. PyTorch, CUDA et enveloppe de calcul

### 10.1. Priorité au temps mesuré sur la machine cible

Dimensionner le premier profil pour une RTX 3060 Laptop de 6 Go, à confirmer par `doctor`. Lire `torch.cuda.is_available()`, le modèle, la mémoire libre, le runtime et les versions avant allocation. Les résultats d’un CPU, d’un GPU différent ou d’une autre version de PyTorch ne sont pas présumés identiques bit à bit. Se reporter aux [notes de reproductibilité de PyTorch](https://docs.pytorch.org/docs/stable/notes/randomness.html) et au [contrôle des algorithmes déterministes](https://docs.pytorch.org/docs/stable/generated/torch.use_deterministic_algorithms.html).

- **CPU.** Ingestion, connexité, énumération, arithmétique rationnelle, audit float64, vérification de faisabilité, agrégation et rendu vectoriel.
- **CUDA prioritaire.** Calcul des prix et volumes par lot, produit des quantités par les pertes potentielles, simulations internes, apprentissage et classement. Mesurer les temps synchronisés, inclure les transferts et comparer à la référence CPU.
- **Précision.** Désactiver TF32 et AMP dans la référence. Activer les algorithmes déterministes, désactiver le choix automatique des noyaux cuDNN, fixer les paramètres d’environnement nécessaires avant initialisation CUDA. Si une opération n’est pas compatible, la remplacer ou l’exécuter sur CPU en l’inscrivant au manifeste. Mixed precision uniquement après validation comparative en DEV.
- **Sorties.** Accumuler les flux de contrôle, le cumul, les quantiles finaux et les scores en float64. Calculer les réseaux d’abord en float32. Ne pas corriger les dépassements en rognant les sinistres extrêmes. Une précision insuffisante déclenche un recalcul de référence ou un statut d’échec.

### 10.2. Organisation tensorielle

Pour $B$ états, $A$ actions, $I$ cellules et $S$ scénarios internes, utiliser des quantités de forme $[B,A,I]$ et des chocs de forme $[B,S,I]$. L’opération `torch.bmm(Q, X.transpose(1,2))` fournit les charges $[B,A,S]$ sous le modèle proportionnel. Éviter la diffusion en $[B,A,S,I]$. Découper par action et trajectoire si nécessaire. Pour des réactions individuelles non linéaires, utiliser un noyau différent et vérifier ses masques d’acceptation.

Sur le cas communal historique, un seul tenseur float32 de dimensions $[32,192,34791]$ consomme environ 815 Mio. Les allocations temporaires s’y ajoutent. La réduction par blocs de cellules est donc essentielle. Pour le cas par comtés, mesurer la taille réelle, sans réserver ce volume par défaut. Grouper les états partageant les mêmes cartes et les mêmes covariables. Stocker les affectations compactes, regrouper les états identiques avant calcul, et conserver les résultats terminaux de chaque trajectoire nécessaires au tri global.

**Huber à 801 têtes.** Un seul tenseur float32 de résidus pour 128 observations occupe environ 313 Mio, avant poids, masque, dérivées et copies. Découper les atomes cibles en blocs de 32 ou 64. Avec $B=128$ et 64 cibles, le résidu occupe environ 25 Mio. Les cibles sont détachées. Pour chaque bloc, accumuler le gradient par rapport aux sorties prédites avec facteur $1/(BN_q^2)$, puis rétropropager une fois à travers le réseau. Ne pas retenir tous les graphes de calcul. Comparer à la double somme dense sur 7 et 31 têtes, y compris un dernier bloc incomplet. Le clipping et la mise à jour s’effectuent une seule fois par lot logique.

**Mémoire et reprise.** Au démarrage, profiler trois tailles de lots, avec marge de 25 % de la mémoire libre initiale. Un échec de mémoire donne une seule réduction contrôlée du micro-lot, puis une reprise depuis le dernier état intact avec mêmes exemples et même taille effective. Journaliser les deux configurations. Si l’ordre numérique affecte le classement au-delà de la tolérance, invalider cette variante en confirmation. Ne jamais réduire le nombre de scénarios ou de têtes à l’insu du manifeste.

**Tolérances initiales.** Égalité rationnelle sur les microtests. Pour le CPU float64, résidu relatif de bilan au plus $10^{-10}$ avec dénominateur $\max(1,|P|+|L|+|C|)$. Comparer GPU et CPU sur les mêmes innovations, tolérance initiale $10^{-5}$ sur les flux normalisés et 0,01 point de base sur le score agrégé. Recalculer les actions presque ex æquo en float64 avant départage. Publier maximum, quantiles d’erreur et désaccords d’action. Ces seuils sont des critères de recette à arrêter sur pilote.

### 10.3. Profil et durée

Profiler calcul de graphe, menu, préparation des tenseurs, simulation, entraînement, sélection, évaluation et génération des figures séparément. Prévoir un préchauffage GPU avant chronométrage et inclure séparément les coûts de compilation et de préparation. Estimer la durée avec le nombre de tâches restantes par famille et les temps médians et 90e centiles du pilote. Signaler une estimation indisponible si le pilote n’est pas représentatif.

Ne pas prétendre qu’une campagne entre dans une durée spécifique sans chronométrage. La grille E06 et les ajustements QR sont des expériences différentes. Les 500 évaluations de E06 n’exigent pas 500 apprentissages neuronaux. La taille de confirmation principale n’a pas à être dupliquée pour chaque diagnostic secondaire.

## 11. Journaux, reprise et preuve de complétude

### 11.1. Messages destinés au chercheur

Un message lisible au début et à la fin de chaque tâche. Pendant une boucle longue, émettre un signal au moins toutes les 30 secondes et à chaque changement de phase. Pour les opérations natives bloquantes, prévoir un fil de surveillance qui indique la dernière unité confirmée. Afficher l’expérience, la méthode, la graine, le bloc courant, l’avancement local et global, le débit, l’estimation de fin, la mémoire et le nombre d’erreurs. Ne pas annoncer une progression inexistante pendant un solveur indivisible.

Exemples illustratifs du format attendu, sans valeur mesurée.

```text
[UTC] START  phase=E01 task=SPACE mode=rational plans=648
[UTC] CHECK  phase=E01 enum=<value> dp=<value> residual=<value>
[UTC] RUN    phase=E05 method=DIRECT-D root=303 block=CONF
             paths=<done>/<total> tasks=<done>/<total>
             rate=<paths_s> eta=<hh:mm:ss> gpu_peak=<MiB>
[UTC] TRAIN  phase=E08 head=801 stage=<stage> update=<done>/<total>
             loss=<value> grad_norm=<value> crossed=<share> skipped=<n>
[UTC] SAVE   shard=<name> rows=<n> checksum=<digest> resume=<cursor>
[UTC] END    status=<status> seconds=<duration> warnings=<n>
```

Le terminal de confirmation peut afficher les diagnostics techniques en continu. Les scores comparatifs sont produits après fermeture de la banque pour limiter les décisions opportunistes en cours de campagne.

En parallèle, écrire `events.jsonl` en ajout seul, `progress.json` de manière atomique, `failures.parquet` et `timing.parquet`. Chaque événement comporte horodatage UTC, temps monotone, identifiant d’exécution et de tâche, compteur, événement, configuration, état de la mémoire et motif éventuel. Les identifiants de police ou données personnelles ne figurent pas dans les logs.

### 11.2. Checkpoints et arrêts

Sauvegarder à chaque étape et au minimum toutes les cinq minutes pour un apprentissage long. Conserver réseau, cible, continuation gelée, optimiseur, statistiques de normalisation, tampon et pointeur, compteurs, état de l’environnement, générateurs Python/NumPy/Torch/CUDA, données déjà consommées et signatures des banques. Pour la simulation, reprendre au premier fragment absent ou invalide. Ne jamais concaténer deux fois le dernier bloc.

| Statut | Sens | Action |
|---|---|---|
| PASS | Calcul terminé et contrôles vérifiés | Autoriser les étapes dépendantes |
| INFEASIBLE | Impossibilité démontrée dans le domaine déclaré | Rapporter séparément. Ne pas lui donner un score zéro |
| NO_CANDIDATE | Le menu n’a trouvé aucune action valide | Vérifier le domaine élargi et compter l’échec de recherche |
| UNKNOWN ou TIMEOUT | Ressources insuffisantes ou borne non conclue | Garder les bornes valides, l’écart et le dénominateur |
| IMPRECISE | Précision insuffisante sur la banque gelée | Conserver l’effet et suspendre la conclusion précise |
| FAILED | Données, calcul, fuite, intégrité ou non-finitude | Isoler la tâche et bloquer toute revendication qui en dépend |
| NOT_RUN | Expérience non exécutée | Mentionner le motif et ne pas la comptabiliser comme validée |

Tester une interruption au milieu d’un lot, une corruption de fragment, un redémarrage après changement de configuration et un changement d’ordre des méthodes. Le mode strict exige la même sortie sur une plate-forme identique déterministe. Une différence matériel/logiciel requiert un contrôle de tolérance documenté.

## 12. Publication des figures et des tableaux

### 12.1. Identité graphique

Fond blanc, texte bleu encre `#18324B`, procédure mobile vert profond `#00796F` avec cercle plein, carte fixe bleu acier `#355C91` avec carré vide, révision annuelle ocre `#A96012` avec triangle, réfutation ou perte rouge brique `#A54424`, diagnostic QR violet `#735598` avec losange. Gris auxiliaire `#687583`. Ne jamais laisser une conclusion dépendre seulement du rouge et du vert. Réutiliser les mêmes symboles et traits dans les six figures, y compris les légendes.

Pour des cartes de variations signées, utiliser une échelle divergente aux deux extrémités sombres et au centre clair. Les cartes de niveaux nécessitent une échelle séquentielle. Comparer les panneaux sur une échelle commune quand les unités coïncident. Tout écrêtage visuel doit être signalé avec le nombre de valeurs hors échelle. Les observations brutes restent dans les fichiers de données.

Produire PDF vectoriel, SVG et aperçu PNG à 450 dpi. Prévoir une largeur finale de 85 à 90 mm ou 170 à 180 mm, polices d’au moins 8 points à taille finale. Incorporer les polices. Utiliser Matplotlib pour les tracés scientifiques, GeoPandas pour les géométries, aucun titre massif dans le canevas. Vérifier niveaux de gris, déficiences rouge–vert, découpage des légendes, valeurs extrêmes et correspondance entre échelles. Au besoin simplifier les géométries uniquement dans une copie de rendu.

### 12.2. Contrat de génération

| Sortie | Source figée | Composition et contrôles |
|---|---|---|
| F2 `risk_validation` | `geo_errors` et `calibration_bins` | Carte de l’erreur signée et diagramme des déciles observé/prédit, unités par année-contrat. Hachurer le faible support |
| F3 `revision_value` | `exact_cost_curve` | Trois panneaux, courbe de gain en fonction du coût, zone des bornes certifiées, ligne zéro. Reproduire le coude à $9/8$ |
| F4 `search_losses` | `oracle_gaps` | Segments alignés par arbre, couleur et motif pour filtrage, génération et sélection. Somme exacte des longueurs |
| F5 `retained_exposure` | `cell_effects` et `boundaries` | Cartes jumelles du prix et du volume en %, frontières ajoutées et retirées, encart par décile. Pas de sélection de la meilleure graine |
| F6 `paired_outcomes` | `seed_scores` | Cinq contrastes par procédure, origine fixe, axes gain de moyenne et baisse d’ES en points de base, droite d’indifférence. Symboles ouverts ou pleins |
| F7 `participation_cost` | `stress_cells` | Matrices 5 × 5 appariées, élasticité en abscisse et coût en ordonnée. Valeurs signées, hachures de précision, croix d’infaisabilité |
| T2 `prediction` | `observed_metrics` | Volumes, événements, ratios, erreurs et dépendance. Chaque référence doit utiliser la même population |
| T3 `exact_results` | `exact_cost_curve` et `oracle_gaps` | Comptes résolus, valeur, seuil, écart des bornes, regret du menu |
| T4 `accounts` | `ledger_summary` et `coverage_summary` | Rapprochement monétaire, volumes et indice pondéré par pertes, nombre de révisions et couverture du groupe exposé |
| T5 `policy_results` | `seed_scores` et `paired_uncertainty` | Moyenne, ES, $J$, contraste principal, précision et dispersion, dénominateur des réplications |
| T6 `sensitivity_compute` | `stress_cells`, `qr_diagnostics` et `timing` | Deux panneaux, hypothèses économiques puis résolution numérique, coût et taux d’échec |

F1 et T1 appartiennent à la source LaTeX du plan de l’article. Ne pas les renuméroter à l’export Python. Insérer les appels `\label` après `\caption`. Les tableaux LaTeX utilisent `booktabs`, des arrondis cohérents et aucun trait vertical. Produire les chiffres du texte depuis les mêmes agrégats. Dans l’environnement ci-dessous, le générateur fournit les lignes complètes, y compris les effectifs et les unités.

```latex
\input{tables/policy_results_rows.tex}
\begin{table*}[tbp]
\centering
\caption{Out-of-sample performance of the frozen pricing procedures.}
\label{tab:policy-results}
\small
\begin{tabular}{@{}lrrrrrr@{}}
\toprule
Procedure & Mean & Adverse ES & $J$ & $\Delta J$ (bp)
 & MC half-width (bp) & Runs \\
\midrule
\PolicyRows
\bottomrule
\end{tabular}
\par\smallskip
\begin{minipage}{0.94\linewidth}
\footnotesize
The first three measures are in thousands of constant currency units.
Differences use the same discounted reference premium and the fixed-map
procedure. Monte Carlo uncertainty is conditional on the fitted rules.
\end{minipage}
\end{table*}
```

Le fichier de lignes définit une macro `\newcommand{\PolicyRows}{...}` dont chaque ligne se termine par un double antislash. Il est lu avant le tableau. Cette dépendance est produite par `publish`. Compiler un test complet avec des données de test identifiées, puis remplacer les entrées de test avant toute diffusion. Ajouter en annexe les cinq contrastes et les statistiques de dispersion.

### 12.3. Données de preuve et audit de publication

Chaque ligne de trajectoire conserve la clé composée d’expérience, bloc, hypothèse, méthode, graine et scénario. Chaque pas ajoute la date, le nœud d’information, la carte, le prix, les quantités, les flux, le nombre de révisions et la cause éventuelle de refus. Une signature de carte doit renvoyer à une table permettant de reconstruire les affectations réelles. Un nom « PRICE=1 » seul ne suffit pas.

Pour limiter le disque, conserver les flux par trajectoire et les décisions uniques dédupliquées, compresser les champs, mémoriser les banques par blocs et les entrées nécessaires à la régénération. Ne pas dupliquer une matrice cellule × action pour chaque trajectoire si une même histoire est réellement partagée. Publier le coût de stockage avant confirmation.

Chaque figure possède un CSV ou Parquet source, un fichier de spécification, un script déterministe, une légende, une description d’accessibilité et une empreinte de sortie. Chaque chiffre dans le texte possède une entrée dans `claim_evidence.csv` avec section, libellé, formule, source, filtres, unité, arrondi, réplicats et statut. Un test recalcule les moyennes, totaux et contrastes depuis les trajectoires. Une valeur de tableau sans source, une cellule dupliquée ou un graphique lié à une autre banque bloque la diffusion.

## 13. Plan d’exécution et décision de lancement

| Étape | Travail à livrer | Condition de passage |
|---|---|---|
| P0 | Lecteur V13 et manifeste de référence | Résultats historiques et collisions reproduits, aucun fichier historique modifié |
| P1 | Comptabilité CPU, demande, tarifs, test des atomes et graphe | Tous les contrôles d’unités, assiettes, budget et invariance passent |
| P2 | Énumération, programmation sur arbre et certificats | Accord des deux voies, seuil $9/8$, cas $10/3$, cas nul et classement instable |
| P3 | Audit NFIP, périmètre et diagnostics de support | Dénominateur justifié ou bascule déclarée vers l’étude semi-synthétique |
| P4 | Références de risque, méthodes annuelles et recherche directe | Comparaison à prix seuls, calendrier respecté, première estimation de durée |
| P5 | Tenseurs CUDA et QR en DEV | Comparaison CPU/GPU, gradients par blocs, absence de fuite et profil de mémoire |
| P6 | VAL, règles de classement, tailles et gel du plan | Manifestes complets, banques disjointes, aucune lecture des résultats CONF |
| P7 | CONF et sensibilités enregistrées | Tous les statuts comptés, cinq répétitions visibles, audit des écarts |
| P8 | Export et reconstruction hors ligne | Six figures, cinq tableaux calculés et annexes régénérés depuis une copie propre |

**Première livraison logicielle recommandée.** Construire P0 à P2 en premier, avec un test exécutable sans GPU ni téléchargement. En parallèle du développement ultérieur, valider la faisabilité des données de P3 avant d’engager les entraînements coûteux. Un oracle sans gain peut conduire à un bon résultat de recherche si le domaine est crédible et la borne informative. Un réseau gagnant avec des assiettes incohérentes ne permet aucune conclusion actuarielle.

