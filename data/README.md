# Données et reproduction du projet Cboe

Le principal actif et les comparaisons de prévision utilisent **SPX et VIX Cboe**. SPY, BND, GLD et le cash USD sont les flux distincts des applications économiques. Les anciens fichiers FRED sont préservés pour l’audit de migration et la reproduction historique, sans alimenter le calcul Cboe.

## Parcours actif

Le [manifeste Cboe](cboe_capture_20261205.json) identifie les deux CSV et leurs empreintes. Capture entière : SPX 13 091 lignes depuis le 2 janvier 1975 ; VIX 9 331 depuis le 2 janvier 1990. Le calcul principal garde le préfixe du 1er décembre 2016, les autres études leurs préfixes gelés. La série complète comporte des anomalies de calendrier avant 2000, détaillées dans le [cours](../COURS_PROJET.md#21-une-source-principale-et-plusieurs-périodes-justifiées), sans compression ni imputation des fenêtres. La reconstruction du VIX avant septembre 2003 n’est pas assimilée à une réception contemporaine.

```text
data/licencie/
├── cboe_20261205/
│   ├── capture.json
│   ├── SPX_History.csv
│   └── VIX_History.csv
└── reproduction_20261205/
    ├── spy_cash_20261205/     # manifest.json, execution.csv, SOFR et preuves
    └── multi_asset_20261205/  # manifest.json, SPY.csv, BND.csv, GLD.csv et preuves
```

```bash
python run.py --consolider-cboe data/licencie --sortie-consolidation results/runs/consolidation_nouvelle
```

La destination doit être neuve. Ce service recalcule les prévisions principales Cboe puis les trois applications avec ces prévisions **en mémoire**. Il n’exige ni `raw/SP500.csv` FRED, ni l’ancien `predictions_local.csv`. Les manifestes économiques conservent leur ascendance historique ; leurs prix et flux ne sont pas modifiés. Le résultat identifie explicitement l’empreinte des prévisions Cboe qui remplace l’entrée historique. Les observations, prévisions et trajectoires sont enregistrées localement, hors Git. `python run.py` et `projet.ipynb` consultent la [référence Cboe](../results/cboe_principal.json), sans téléchargement ou fit.

Le [README](../README.md#reproduire-sur-les-captures-exactes) décrit l’environnement et les commandes des six études et de profondeur. Le [cours](../COURS_PROJET.md#12-code-reproduction-et-lecture-critique-de-la-remise) justifie unités, dates, source et limites. Les seules captures d’archives supplémentaires requises pour `--audit-sources-historiques` sont décrites ci-dessous.

## Archives FRED et flux économiques conservés

La suite documente les fichiers historiques, leurs reçus et les conventions économiques toujours utilisées. **Les SHA de prévisions FRED cités ici restent des preuves d’archives**, et ne représentent pas les prévisions Cboe courantes.

## Inventaire historique et données économiques

| Fichier | Source et convention | Couverture et accès |
|---|---|---|
| `SP500.csv` | S&P DJI via FRED, `SP500`, clôture de l’indice de prix en points, hors dividendes | 2 608 lignes de calendrier brut, du 1er décembre 2016 au 30 novembre 2026. Capture originale locale. |
| `VIX_History.csv` | Cboe, `CLOSE`, VIX annualisé en points | 9 327 lignes, du 2 janvier 1990 au 30 novembre 2026. Capture originale locale. |
| `VIXCLS_crosscheck.csv` | FRED, `VIXCLS`, contrôle de la clôture du VIX | 2 846 lignes de calendrier brut, du 4 janvier 2016 au 30 novembre 2026. Capture originale locale. |
| `SPY.csv`, `BND.csv`, `GLD.csv` | Tiingo EOD en USD, distributions et splits traités par le moteur, précision BND rapprochée de Vanguard | 1 476 clés de séance par actif, du 31 décembre 2020 au 16 novembre 2026. Captures originales locales. |
| `nyfed_sofr.json`, `nyfed_sofrai.json` | Fed de New York, voir les unités et l’avis d’attribution ci-dessous | 1 465 dates de valeur du 4 janvier 2021 au 16 novembre 2026. Captures incluses dans le dépôt. |
| `predictions_local.csv`, `execution.csv` | Sorties locales générées par l’étude SPX et le raccordement SPY–cash | Les agrégats de prévision, les clés et le budget SPX sont suivis dans `results/`. Les fichiers datés restent dans la capture locale. |

Les dates de marché suivent XNYS et l’heure de New York. Une date de séance n’atteste pas l’heure historique de réception. Le support apparié SPX/VIX du devoir compte 2 512 séances. Les empreintes SPX/VIX et les conventions de tolérance figurent dans la [preuve de reproduction](../results/reproduction_remise.json). Celles des fichiers économiques sont dans les manifestes locaux. Le contrôle final a revérifié les deux manifestes économiques et reproduit le flux d’exécution SPY–cash.

| Donnée économique locale | SHA256 |
|---|---|
| SPY | `f3965be9bfdf484a1d9f06926b69e831406e7683cc4d5be217673096029d4ca9` |
| BND | `9dfa0080c03d26162ae863b30a4c8865d8851fe77db2f22278ba3426d20d88c9` |
| GLD | `c8c409d26d51c5ec425e849903171331a7e3462a311737b2cb632940d9d3fb45` |
| Prévisions datées | `1a397e42a112acfcf0e8a1d7fe3f406a05ab91a568863abcd2fac1b9fe383f8d` |
| Flux SPY–cash | `319bdc9847a4c05d617d0231760b96775349749ffd110ff70f3efa7a363e5e56` |

## Reproduire les archives FRED

Les données de marché restent dans un dossier local dont l’utilisation est couverte par les droits du lecteur. Les chemins des manifests sont relatifs. Ce dossier peut être déplacé sans modifier la configuration scientifique.

```text
reproduction/
├── autorisation.json
├── raw/
│   ├── SP500.csv
│   ├── VIX_History.csv
│   └── VIXCLS_crosscheck.csv
├── multi_asset_20261205/
│   ├── manifest.json
│   ├── predictions_local.csv
│   ├── SPY.csv
│   ├── BND.csv
│   └── GLD.csv
└── spy_cash_20261205/
    ├── manifest.json
    ├── execution.csv
    ├── nyfed_sofr.json
    ├── nyfed_sofrai.json
    └── source_receipt.json
```

Sur Apple Silicon, utiliser la recette [Conda historique](../environment.yml) avant de sélectionner ce noyau dans Jupyter.

```bash
conda env create -f environment.yml
conda activate sp500-volatilite
python -m pip install -r requirements.txt
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
```

Le Mac de travail utilise un environnement indépendant `.conda-env` dans le dépôt universitaire. Pour le reproduire sur Apple Silicon, créer cet environnement depuis la racine du dépôt avec `conda env create --prefix ./.conda-env -f environment.yml` et utiliser son exécutable `.conda-env/bin/python`. Pour les comparaisons Cboe, installer ensuite `python -m pip install xgboost==2.1.1` dans ce même environnement. Le fichier Conda fixe le runtime `llvm-openmp` utilisé pour charger cette bibliothèque.

## Comparaisons Cboe : contrats de capture

L’expérience Cboe utilise les deux fichiers originaux du diffuseur. Le SPX est l’indice de prix en points à la clôture américaine. Le VIX utilise la colonne `CLOSE`, en points de volatilité annualisée. Le lot conserve les deux fichiers hors Git. Les tableaux du devoir publient les statistiques calculées par le groupe, sans séries de prix ni prévisions datées. [Tableau de bord SPX](https://www.cboe.com/us/indices/dashboard/spx/) · [Fichier SPX](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv) · [Historique VIX](https://www.cboe.com/tradable_products/vix/vix_historical_data) · [Conditions Cboe, §§2 et 5](https://www.cboe.com/terms/)

Le dossier local contient `SPX_History.csv`, `VIX_History.csv` et `capture.json`. Le [manifeste de la capture du 5 décembre](cboe_capture_20261205.json) contient les liens directs et les empreintes exactes. L’export du site évolue. Si les octets téléchargés diffèrent de la capture, le calcul s’arrête avant l’entraînement. Les CSV restent sur le poste du lecteur.

| Fichier capturé | Couverture brute | SHA256 |
|---|---|---|
| `SPX_History.csv` | 13 091 clés, du 2 janvier 1975 au 4 décembre 2026 | `3d3d75c9b34838c37e9be1cf71ae8c3eeb1af2dd3c3e11f8d1e5c266d53c901d` |
| `VIX_History.csv` | 9 331 clés, du 2 janvier 1990 au 4 décembre 2026 | `768a06929407201bd6e943863f641ff3572bce7ef07453bd6728ef6bc95cb0c6` |

Dans un clone du dépôt, après avoir activé l’environnement Python, récupérer les fichiers auprès de Cboe pour une analyse personnelle non commerciale. Un nouveau dossier local évite d’écraser une capture existante.

```bash
mkdir -p data/licencie &&
SPX_CBOE_DIR=$(mktemp -d data/licencie/cboe.XXXXXX) &&
cp data/cboe_capture_20261205.json "$SPX_CBOE_DIR/capture.json" &&
curl -fLSs 'https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv' -o "$SPX_CBOE_DIR/SPX_History.csv" &&
curl -fLSs 'https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv' -o "$SPX_CBOE_DIR/VIX_History.csv" &&
python run.py --etudes-cboe "$SPX_CBOE_DIR"
```

Avec une capture exacte déjà présente, passer directement son dossier à `python run.py --etudes-cboe DOSSIER`.

Le notebook local lit le sous-dossier `cboe_20261205` de `DOSSIER_DONNEES` et exécute les mêmes calculs que le CLI. Le VIX est d’abord aligné sur XNYS, puis retardé d’une séance. La plage du 6 octobre 2011 au 30 novembre 2026 compte 3 809 séances SPX et VIX complètes. Trente-quatre dates supplémentaires VIX restent hors de ce calendrier. Les fenêtres utilisent cette plage. Les modèles et leurs références utilisent le préfixe du 1er décembre 2016. [Protocole et résultats](../COURS_PROJET.md#73-les-six-comparaisons-intégrées)

L’étude distincte de profondeur utilise les mêmes octets. L’ancre GARCH préquentielle exploite un préfixe **SPX seul** validé depuis le 2 janvier 2009. Le lot étendu post-lancement commence le 22 septembre 2003. Le lot rétrospectif commence le 3 janvier 2000, sans trous XNYS sur les deux captures, et vérifie séparément l’usage du VIX reconstruit. Les calendriers et changements de définition VIX sont détaillés dans le cours. Lancer `python run.py --profondeur-cboe DOSSIER --archive-profondeur NOUVEAU_DOSSIER` ou les sensibilités `--profondeur-etendue` et `--profondeur-retrospective`. Les fichiers datés restent dans `results/runs/`. [Cours §29](../COURS_PROJET.md#8-profondeur-historique-récence-et-réestimation) · [Agrégats](../results/profondeur_cboe.json)

## Reproduction du protocole historique

Le notebook actif utilise `DOSSIER_DONNEES / "reproduction_20261205"` uniquement pour ses flux ETF/cash. La reproduction FRED passe par les commandes CLI historiques ci-dessous ; elle ne constitue plus le principal du notebook.

```bash
python run.py --recalculer --donnees /chemin/vers/reproduction/raw --autorisation /chemin/vers/reproduction/autorisation.json
python run.py --tout /chemin/vers/reproduction
```

La première commande recalcule la prévision avec les trois captures seules et leur reçu. Les manifestes économiques sont aussi utilisés par le notebook courant avec ses prévisions Cboe explicites. `--tout` reste le contrôle complet de l’archive FRED.

Le calcul reconstruit le flux SPY–cash à partir des ouvertures, distributions et deux réponses SOFR archivées. Il contrôle ses octets contre `execution.csv`. Il refait ensuite les variables, les diagnostics, la validation et les prévisions SPX. Le CSV recalculé doit retrouver l’empreinte attestée avant le calcul des portefeuilles. [Conventions SPY–cash](#entrées-du-lot-économique-spycash) · [Conventions des trois ETF](#4-portefeuille-actions-obligations-et-or) · [Preuve de reproduction](../results/reproduction_remise.json)

### Captures publiques du cash USD

Les deux réponses officielles de la Fed de New York récupérées le **5 décembre 2026** peuvent être redistribuées sous ses conditions d’attribution. Chaque réponse porte sur 1 465 dates de valeur du **4 janvier 2021 au 16 novembre 2026**, en USD. Une date de valeur identifie le jour auquel le taux s’applique. Le calcul du portefeuille utilise ces données pour valoriser la poche cash entre ouvertures. [Documentation de l’API officielle](https://markets.newyorkfed.org/static/docs/markets-api.html)

| Fichier exact utilisé | Champ exploité et unité | SHA256 |
|---|---|---|
| [Secured Overnight Financing Rate](nyfed_sofr.json) | `percentRate`, taux annualisé en pourcentage, convention ACT/360 | `e9bdbd3278826806d552432c3372d4b2fe40d3ee08dd8a9416411925543a8286` |
| [SOFR Averages and Index](nyfed_sofrai.json) | `index`, niveau cumulé sans unité | `2896ddce9712b62543a0d8555da6b277575fb650935501f6e27ace40f5b8354b` |

Si une de ces copies manque dans `reproduction/spy_cash_20261205/`, le code prend le fichier GitHub du même nom et vérifie la même empreinte. Les deux fichiers sont les réponses brutes de l’[endpoint SOFR](https://markets.newyorkfed.org/api/rates/secured/sofr/search.json?startDate=2021-01-04&endDate=2026-11-16) et de l’[endpoint SOFR Averages and Index](https://markets.newyorkfed.org/api/rates/secured/sofrai/search.json?startDate=2021-01-04&endDate=2026-11-16). Le flux mixte `execution.csv` combine ces taux avec les prix SPY. Il reste dans le dossier local.

> © 2026 Federal Reserve Bank of New York. Les données SOFR et SOFR Index sont soumises aux conditions affichées sur newyorkfed.org. La Fed de New York décline la responsabilité de leur publication par le projet RynSi/sp500-volatility-ml-groupe, n’approuve ni ne parraine cette republication et décline toute responsabilité concernant leur utilisation.

La redistribution conserve les conditions de la Fed de New York. Elles précisent que les données utilisées pour calculer le SOFR proviennent sous licence de DTCC Solutions LLC, qui décline la responsabilité du contenu avec ses affiliés et fournisseurs. [Conditions de la Fed de New York, « Permissible Use » et « Reference Rates »](https://www.newyorkfed.org/privacy/termsofuse.html)

## Archives FRED : autorisation et contrôle de capture

La reproduction exacte demande deux choses. Il faut une permission écrite couvrant l’usage des trois fichiers dans le projet ML pour les personnes concernées, puis une copie qui concorde octet pour octet avec les empreintes. L’exécution par le professeur et la redistribution publique sont deux périmètres à vérifier séparément.

1. Demander à la bibliothèque ou au service de données quelles licences couvrent le S&P 500 de prix, le VIX et le fichier de contrôle VIXCLS pour cet usage. Le catalogue public WRDS référence `cboe_all`, avec une couverture annoncée jusqu’au 30 novembre 2026 lors de la consultation du 2 décembre. Cette fiche établit une piste d’accès, pas la souscription de l’université ni la présence des trois fichiers exacts. [Catalogue WRDS](https://wrds-www.wharton.upenn.edu/pages/about/data-vendors/cboe-chicago-board-options-exchange/)
2. Conserver la référence écrite dans un reçu local avec `scope`, `permission_reference` et les trois `sha256` décrits dans le cours. Pour un portail avec authentification, utiliser un export local autorisé. L’acquisition optionnelle du script exige des URL HTTPS institutionnelles stables sans redirection, paramètres d’URL ni identifiants.
3. Lancer d’abord `python -c 'from run import capture_status; print(capture_status("data/raw"))'` pour contrôler les empreintes. Un fichier équivalent dont l’empreinte diffère relève d’un nouveau lot. Les résultats d’origine restent accessibles par le parcours archive.

Le parcours `--amplitudes` utilise une capture locale et un reçu dont le champ `scope` vaut `spx_amplitude_shape_educational_ml`. La référence écrite indiquée doit couvrir cette nouvelle comparaison. Un reçu limité à la reproduction historique couvre un autre usage. Le lanceur vérifie les empreintes et le contenu du reçu. Le détenteur des droits établit la portée de l’autorisation. [Protocole et commande](../COURS_PROJET.md#10-inventaire-de-recherche-et-périmètre-gelé)

Pour une étude complémentaire sur la capture d’origine, `--etude-modeles` vérifie la portée `spx_supplementary_educational_ml` et les trois empreintes de remise. Une référence acquise qui couvre l’usage peut être réutilisée. Pour une autre capture déjà préparée aux trois schémas de la table, la commande suivante vérifie ses propres empreintes. Le reçu indique aussi `source`, qui identifie le fournisseur et le champ SPX. Le responsable compare sa couverture et ses niveaux sur le chevauchement avant toute comparaison à l’historique.

```bash
python run.py --etude-modeles fenetres --nouvelle-capture --donnees /chemin/vers/capture --autorisation /chemin/vers/recu.json
```

Le 5 décembre, les accès du laboratoire ont renvoyé un refus sur les indices SPX et VIX chez Massive. Tiingo fournit bien SPY, mais le symbole `SPX` y a renvoyé Spenda Limited et `VIX` est absent. Aucun nouvel export institutionnel de l’indice de prix n’était disponible dans le dossier. [Clôture des expériences](../CONTINUATION.md)

## Entrées du lot économique SPY–cash

Le lot utilise les prévisions SPX du fichier d’évaluation par date dont l’empreinte est attestée. Il ne refait aucun fit. Le fichier d’exécution SPY–cash provient d’un flux autorisé distinct, en USD, sur le calendrier XNYS. La première ouverture simulée est le 5 janvier 2022 et la dernière liquidation le 16 novembre 2026. Pour calibrer le témoin fixe, il faut la continuité à partir du 4 janvier 2021.

Le CSV d’exécution doit avoir exactement quatre colonnes dans cet ordre. Chaque ligne représente une séance.

| Colonne | Convention |
|---|---|
| `session` | Date de séance XNYS, ISO AAAA-MM-JJ, unique et croissante |
| `open_usd` | Prix de marché SPY à l’ouverture, positif, source indiquée |
| `spy_gross` | Facteur de rendement total entre cette ouverture et la suivante. Splits et distributions traités une seule fois, selon la convention de réinvestissement documentée. |
| `cash_gross` | Facteur de cash en USD pour le même intervalle, calendrier monétaire rapproché et jours non ouvrés traités. |

La dernière ligne fournit un cours d’ouverture. Ses deux facteurs ne sont pas utilisés. Les chemins relatifs sont résolus depuis le manifeste. Le fichier privé de prévisions contient `origin`, `label_end`, `main`, `stress` et les sept colonnes attestées du modèle. La preuve d’identité porte sur l’archive complète, avec 61 dates principales et 1 212 quotidiennes. L’index XNYS est reconstruit avant contrôle de couverture. Le moteur n’impute ni prix ni rendement cash.

Le manifeste local contient `scope` égal à `spx_forecast_spy_cash_economic_research`, `config_sha256` égal à l’empreinte de `configs/portfolio.json`, `execution_contract` égal à `SPY_USD_open_to_open_total_return_and_USD_cash_gross` et `cash_definition` décrivant le taux, son calendrier et sa convention de calcul. L’objet `rights` donne les références écrites pour `forecasts`, `spy_execution`, `cash` et `derived_aggregates`. Les deux entrées `forecasts` et `execution` ont chacune `path`, `sha256` et `source`. Le code vérifie ce rattachement. Le détenteur des droits détermine l’autorisation réelle. Éviter de copier le reçu, les prix et les trajectoires dans Git.

```bash
python run.py --portefeuille /chemin/vers/reproduction/spy_cash_20261205/manifest.json
```

Le notebook repère `spy_cash_20261205/manifest.json` dans le sous-dossier `reproduction_20261205` et appelle le même service. Le 4 décembre 2026, les 36 ouvertures absentes du SPY local ont été vérifiées en mémoire chez Tiingo. Le cash USD a été apparié via le SOFR Index et le SOFR sur les dates de valeur, avec la convention ACT/360 pour les jours entre fixings. Le lot complet a été exécuté localement le 5 décembre sur 61 décisions. [Contrôles des sources et de l’arrondi](../COURS_PROJET.md#123-ce-qui-doit-être-prouvé-avant-validation-finale) · [Clôture et reproduction](../COURS_PROJET.md#9-passer-des-prévisions-au-budget-de-risque-et-aux-portefeuilles)

## 4. Portefeuille actions, obligations et or

Préparer **trois exports CSV bruts** de SPY, BND et GLD, avec les 1 476 séances XNYS du 31 décembre 2020 au 16 novembre 2026 inclus. Les colonnes nécessaires sont `date`, `open`, `close`, `divCash` et `splitFactor`. Les prix sont en USD, le dividende par part est rattaché à la date ex-dividende et le facteur vaut 1 les jours sans split. Les colonnes déjà ajustées sont ignorées. Le module interprète `date` comme une clé de séance. Il aligne lui-même prix et distributions dans la base de parts de fin de capture, contrôle les trois calendriers et conserve la précision Vanguard du 1ᵉʳ septembre 2026 pour BND. Aucune construction manuelle de rendements n'est nécessaire. [Conventions Tiingo EOD](https://www.tiingo.com/documentation/end-of-day) · [Registre Vanguard BND](https://investor.vanguard.com/irr/funds/profile/BND.json)

Le manifeste JSON local se compose des champs suivants.

| Champ | Valeur ou rôle |
|---|---|
| `scope` | `spx_forecasts_spy_bnd_gld_educational_portfolio` |
| `price_contract` | `USD_raw_EOD_open_close_divCash_splitFactor` |
| `config_sha256` | Empreinte de [multi_asset.json](../configs/multi_asset.json) |
| `forecasts` | `path`, `sha256` et `source` du fichier privé de prévisions historiques attesté |
| `prices` | Un objet par symbole `SPY`, `BND`, `GLD`, contenant `path`, `sha256` et `source` de son export brut |
| `rights` | Références documentées pour `forecasts`, `market_data` et `derived_aggregates` |

Les chemins relatifs sont résolus depuis le dossier du manifeste. À partir de ces fichiers, le programme reconstruit les rendements, les covariances, les poids et la richesse après frais. Le fichier privé de prévisions SPX est le même que pour le budget SPX. Les sorties financières par date et les droits restent locaux.

```bash
python run.py --multi-actifs /chemin/vers/reproduction/multi_asset_20261205/manifest.json
```

Le notebook repère `multi_asset_20261205/manifest.json` dans le sous-dossier `reproduction_20261205` et appelle le même service. Avec les droits requis, `AFFICHER_VALEURS_LOCALES` montre les deux matrices et les poids de la première décision, ses frais et son rendement net. Si `DOSSIER_DONNEES` vaut `None`, le notebook affiche les agrégats dont la diffusion est autorisée. [Lecture d'une date et preuve des entrées](../COURS_PROJET.md#94-construire-la-covariance-spybndgld)
