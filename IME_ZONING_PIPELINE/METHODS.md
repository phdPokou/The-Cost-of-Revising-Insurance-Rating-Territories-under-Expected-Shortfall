# Périmètre empirique, contrats de calcul et contrôle de livraison

## Quel résultat peut-on défendre ?

La section 4 du plan autorise le scénario français lorsque les contrats et paiements NFIP ne sont pas exploitables. Les fichiers fournis ne contiennent ni portefeuille NFIP ni paiements individuels. Le programme sélectionne explicitement la branche `FRANCE_CATNAT`. La réponse empirique est un dénombrement de reconnaissances administratives. La comparaison économique est conditionnelle à un modèle de pertes et de demande simulées. Aucune conversion en euros, extrapolation climatique, mesure de résiliation ou estimation de prime commerciale ne découle des fichiers.

La procédure principale compare DIRECT-D à DIRECT-F avec les mêmes informations, frais et trajectoires exogènes. Elle évalue le droit de réviser la carte pour deux procédures de recherche à budget donné. Un écart négatif est admissible. L’optimalité ne vaut que pour les expériences finies explicitement énumérées. Le diagnostic peut produire des cartes entièrement nulles. Il sert à vérifier la chaîne logicielle.

## Registre d’exécution

Chaque ligne est un appel explicite depuis `main()`. Les noms des sources sans extension désignent les CSV de `metrics/`. Tous les tableaux paraissent aussi en TeX. Les six figures ont une version vectorielle PDF, une SVG et une PNG à 300 dpi selon la consigne de livraison. F1 et T1 appartiennent à l’article.

| Étape | Module et fonctions | Contenu et preuve | Sorties |
|---|---|---|---|
| E00 | `core.audit_legacy` | Vérification V13 à décisions fixées, quatre postes, 17 factures, recouvrement des identifiants historiques | `E00_legacy`, `E00_overlap.json` |
| E01 | `exact.exact`, `rational`, `analyse`, `augmented_dp` | Arbres à deux signaux, cas à cumul réalisé, dual de l’ES, seuils et résidus | F3, T3, `exact_cost_curve`, `rational.json` |
| E02 | `exact.oracle_gaps` après `analyse` | Univers, menu, sous-ensemble et choix SELECT sur loi finie commune | F4, T3, `oracle_gaps` |
| E03 | `data.prepare`, `estimates`, `validate_observations` | Admissions, géométrie, incidence et dépendance hors apprentissage | F2, T2, `observed_metrics`, `geo_errors`, `calibration_bins` |
| E04 | `experiments.accounts`, `policies.competitors`, `Market.ledger` | Règles, pilote de précision, bilan par période, couverture et changements de frontières | F5, T4, `ledger_summary`, `coverage_summary`, `cell_effects`, `boundaries` |
| E05 | `experiments.paired` | Bootstrap des trajectoires entières à politiques fixées, retrait successif des racines en campagne | F6, T5, `seed_scores`, `paired_uncertainty`, `bootstrap_draws` |
| E06 | `experiments.grid` | Élasticité, coût de révision et dépendance. Pour chaque couple élasticité et dépendance, gel au coût 1 puis réoptimisation | F7, T6, `stress_cells` |
| E07 | `experiments.sensitivity`, `variants` | Stress, horizons, hypothèses de marché, topologie, coûts et variante historique pénalisée DEV | T6, `sensitivity`, `scenario_ranks`, `large_dates` |
| E08 | `experiments.diagnostic`, `learning.train`, `learning.learning` | MSE et QR, classement et sélection croisés, union, erreur sur une banque indépendante, durée et mémoire | T6, `qr_diagnostics`, `qr_scores`, `selection_*.json` |
| E09 | `experiments.numerical`, `replay_check` | Doublement des propositions, des menus et de la banque secondaire, inversion d’ordre, contrôle OFF, gradients denses et reprise | T6, `numerical`, `quality.json` |
| REPORT | `publish.publish`, `reconcile`, `figures`, `tables` | Relecture des flux Parquet, reconstruction de la moyenne, de l’ES et du score, index des sources | `metadata/claim_evidence.csv` et une fiche JSON par export |

## Protocole français

- Géographie fixe de 94 départements de métropole hors Corse. Les géométries sont dissoutes et projetées en Lambert-93. Une longueur de frontière strictement positive définit la connexité principale. Le second graphe accepte les contacts ponctuels. Les deux graphes peuvent coïncider. Les communes sans résident restent dans la topologie. Les réparations sont identifiées.
- Sur le millésime livré, 247 140 lignes GASPAR avant restriction, 25 550 reconnaissances après filtrage et dédoublonnage, 10 869 disponibles pour ajustement. Les codes ICB et IRN sont retenus, une première publication par commune et date de début. Les codes anciens sont agrégés par préfixe départemental. Le journal décrit chaque restriction. Une date commune est une approximation de l’empreinte d’un événement.
- TRAIN 2010–2016, publications au plus tard fin 2016. DEV 2017–2019, VAL 2020–2021, CONF 2022–2024, résultats administratifs arrêtés fin 2025. Les dénominateurs et contours contemporains sont fixés rétrospectivement. Ce choix interdit de revendiquer une reconstitution des portefeuilles historiques. Les années sans ligne admissible dans un département alimentent un dénombrement nul.
- R0 combine incidence locale et moyenne générale avec 500 communes-années de crédibilité. R1 ajuste une intensité de Poisson avec pénalisation des différences de log-intensités entre voisins. R2 rééchantillonne des dates entières avec multiplicités de Poisson. La permutation départementale conserve exactement les marges empiriques de la banque R2. Les co-excès utilisent les paires voisines orientées et les seuils locaux du quantile 90 % sur TRAIN. Le dénominateur nul donne `NA` dans les métriques et bloque la publication si la cellule requise manque.
- Les cartes F2 portent sur R1. Les taux s’expriment par 1 000 communes-années. Les hachures identifient les départements de moins de 200 communes. Aucun montant de paiement n’est observé. La colonne de fréquence de co-excès n’est pas une estimation de TVaR.
- Les populations normalisées définissent les poids de référence. Le coût moyen de scénario est \(100[1+0.07\tanh(\log(\widehat r_i/\bar r))]\), où les deux taux désignent R1 et la fréquence nationale TRAIN. Cette transformation bornée, la charge de 8 %, la fréquence de six dates par an, la part événementielle de 35 %, les intensités lognormales et le régime spatial persistant sont des hypothèses explicites. Le régime est binaire et persiste avec probabilité 0,8. Un signal bruité de précision 0,75 devient disponible après la première décision. Le contrôle 0,5 supprime son information. La permutation économique échange les trajectoires départementales à historique du signal fixé, elle ne garantit pas une indépendance inconditionnelle.
- Les chocs de fréquence et sévérité visent la composante événementielle. La concentration renforce le quintile supérieur de risque, avec et sans normalisation de l’espérance sous les poids de référence. Les tests de politique gelée n’apparaissent que si les actions antérieures restent admissibles et identiques. La colonne `transfer` enregistre les incompatibilités.
- Pour chaque territoire, le volume acquis est \(q_i=w_i/[\theta+(1-\theta)(r_i/b_i)^{\varepsilon_i/(1-\theta)}]\), avec poids \(w_i\), devis \(r_i\), prix de référence \(b_i\), pénétration \(\theta\) et élasticité absolue \(\varepsilon_i\). Chaque devis respecte le budget avant demande et les bandes tarifaires. Le bilan applique les mêmes volumes aux primes et aux pertes. La charge de prix est proportionnelle à la variation logarithmique absolue pondérée. La première carte est libre, le premier ajustement tarifaire est mesuré depuis le prix de référence.
- Le portefeuille de référence a une masse normalisée de un. Le score \(J=\mathbb E[G]-0.75\,\mathrm{ES}_{0.95}(-G)\) utilise le cumul net actualisé \(G\). La dernière masse de queue est fractionnée. Les écarts sont divisés par le budget de devis actualisé commun et multipliés par 10 000. Le coût d’entrée d’une révision est en points de base **annuels**. Les sorties sont en points de base **cumulés**. L’expérience exacte utilise ses propres unités, avec poids de risque un.
- F5 fixe avant comparaison la racine 101 et l’histoire de deux signaux négatifs. Les déciles représentent des moyennes départementales non pondérées. T4 intègre toutes les trajectoires. F6 ne décale pas artificiellement les points superposés. Les intervalles de T5 conditionnent sur les politiques ajustées. L’indicateur de précision de F7 provient d’une linéarisation distincte.

## Ce qui varie entre les deux modes

| Paramètre | Diagnostic | Campagne |
|---|---:|---:|
| Racines | 101 | 101, 202, 303, 404, 505 |
| Niveaux ES sur les arbres | 0,95 | 0,90, 0,95, 0,975 |
| Cartes et cibles tarifaires avant rejet | 9 × 4 | 24 × 8 |
| Propositions, finalistes maximum | 8, 3 | 80, 8 |
| SEARCH, SELECT, VAL | 64, 128, 128 | 256, 8 192, 16 384 |
| CONF par racine | 256 | 32 768 à 131 072 |
| Banque secondaire | 128 | 8 192 |
| Bootstrap apparié | 32 | 2 000 |
| Grille par racine et mode | 18 | 50 |
| Sensibilités E07 | sous-ensemble | 80 configurations dont 17 pénalisées |
| Étapes, transitions, mises à jour E08 | 2, 96, 3 | 4, 2 000, 1 000 |
| Têtes QR dans les deux modes | 201, 401, 801 | 201, 401, 801 |

La graine CLI indexe les cinq répétitions, sans sixième répétition. Les générateurs PCG64DXSM utilisent des sous-flux séparés par phase et bloc. Les procédures partagent leurs innovations au sein de chaque comparaison. Les budgets du pilote dépendent de la demi-largeur estimée avant confirmation, indépendamment du signe du contraste. La taille retenue est dans `snapshots/before_conf.json`. Un intervalle final trop large donne `IMPRECISE`. Ne pas prolonger la banque en fonction du signe. Le bootstrap n’inclut ni l’incertitude d’identification de la loi ni celle du choix des hypothèses.

## Limites d’implémentation à conserver dans le manuscrit

1. Le plan joint décrit aussi une branche NFIP, des options et des extensions. La livraison implémente la branche française. Les observations portent sur une incidence administrative départementale. Le contrôle sur les dix plus grandes dates retire ces dates des totaux TRAIN, sans réentraîner tout le modèle de risque.
2. En grande dimension les politiques sont des arbres de signaux publics à menu fini, avec dépendance à l’offre héritée. Elles ne réagissent pas au cumul monétaire réalisé. Le cas à cumul est vérifié séparément sur trois dates. Les prix et cartes possibles sont construits avant confirmation. L’annuel prend l’offre faisable du catalogue la plus proche de son indication de risque. Les regroupements par fusion adjacente, déplacements et scissions viennent du même catalogue. Aucun optimum mondial n’est revendiqué.
3. Le calcul QR utilise des sommes préfixes triées pour évaluer la double somme de Huber et vérifie les gradients contre une version dense. Les représentations sont des résumés invariants de l’offre, sans garantie de suffisance. L’oracle E02 mesure les pertes de classes imbriquées. L’erreur de classement QR est estimée par relecture simulée, sans substitution d’un réseau neuronal dans chaque arbre exact.
4. E00 rejoue les débits V13 authentiques. E07 est une transposition des pondérations à des variables du nouveau modèle. Il inclut un ajustement QR de développement de 2 étapes de 100 mises à jour pour chaque configuration pénalisée en campagne. Il ne reproduit pas l’environnement V13 original. La sensibilité des coûts n’identifie aucun coût économique observé.
5. Les journaux enregistrent les temps réellement consommés. Le doublement E09 porte sur les propositions, le menu et la banque secondaire. La reprise neuronale se fait aux frontières d’étapes. Un incident mémoire ou une opération non déterministe interrompt le calcul. Le budget n’est jamais réduit à l’insu de l’utilisateur. Le profilage adaptatif de trois micro-lots et la reprise au milieu d’une mise à jour ne sont pas inclus.
6. `RESULTS_FREEZE.json` couvre tous les fichiers du dossier sauf lui-même. Les copies `processed` et `metadata` sous la racine de données sont contrôlées à la création. `--verify` relit le dossier de résultats portable. Il détecte suppression, ajout ou modification du contenu. L’empreinte n’est pas une signature d’auteur. `diagnostic=false` identifie le budget de campagne et ne vaut pas validation scientifique.

## Recette réalisée avant livraison

Sur Linux, Python 3.12 et PyTorch CPU, les huit tests de `tests/test_pipeline.py` passent. Les diagnostics de bout en bout utilisent les trois fichiers réels et l’archive historique. Ils incluent la reprise d’une étape neuronale avec comparaison des poids, 18 fichiers graphiques et 10 fichiers de tableaux. Les cinq TeX ont compilé ensemble avec pdfLaTeX en deux colonnes sans dépassement signalé. Les différences des CSV de métriques entre deux diagnostics identiques se limitent aux colonnes de temps. La version développée a aussi fait l’objet d’un essai séparé des variantes longues sur une seule racine à budgets de calcul réduits. Ces essais n’établissent ni une performance économique ni la parité matérielle. Windows PowerShell, CUDA et la campagne intégrale à cinq racines restent à qualifier sur la machine cible.

