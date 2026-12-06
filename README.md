# Prévision de la volatilité du S&P 500 à 20 séances

[Notebook](projet.ipynb) · [Présentation](presentation/SP500_volatilite_ML.pdf) · [Résultats](results/cboe_principal.json)

## 1. Project Information

- **Project Title:** Prévision de la volatilité du S&P 500 à 20 séances
- **Group Name:** S&P 500 Volatility
- **Group Members:** Rayan Setti, Omar Fakhir, Sophie Zhou, Julia Nguyen
- **Course Name:** AI In Finance
- **Instructor:** Nicolas De Roux et Mohamed El Fakir
- **Submission Date:** 6 décembre 2026

## 2. Project Description

Nous cherchons à prévoir l'amplitude des fluctuations futures du S&P 500, et non leur direction. Nous étudions si le VIX améliore les prévisions fondées sur les rendements historiques et si ces prévisions permettent de mieux gérer le risque d'un portefeuille.

## 3. Project Goal

Comparer les performances hors échantillon de modèles économétriques et de Machine Learning, mesurer l'apport du VIX, étudier l'influence de la profondeur historique et évaluer l'utilité économique des prévisions.

## 4. Task Definition

- **Task Type:** Régression supervisée sur séries temporelles.
- **Input Variables:** Rendements historiques, mesures de risque glissantes, part baissière, mémoire directionnelle et VIX retardé.
- **Target Variable:** Moyenne des carrés des rendements logarithmiques des 20 prochaines séances (Y20).
- **Evaluation Metric(s):** QLIKE (principale), MAE, RMSE, R², R² relatif à EWMA et MAE de volatilité annualisée.

## 5. Dataset Description

### Dataset Overview

- **Number of samples:** 2 512 séances du 01/12/2016 au 30/11/2026, dont 1 200 observations complètes pour le développement. L'étude de profondeur utilise 3 809 séances depuis octobre 2011 et des historiques étendus.
- **Number of features:** Six variables principales, selon la spécification.
- **Target variable:** Y20, proxy de la variance quotidienne future.
- **Data source:** Cboe ([SPX](https://cdn.cboe.com/api/global/us_indices/daily_prices/SPX_History.csv) et [VIX](https://cdn.cboe.com/api/global/us_indices/daily_prices/VIX_History.csv)). Les applications économiques utilisent les ETF SPY, BND et GLD (Tiingo) et les taux SOFR (Fed de New York). Les anciens résultats FRED restent archivés séparément.

### Feature Description

| Feature | Description | Type |
|---|---|---|
| `log_rv5` | Logarithme du second moment des 5 dernières séances | Numerical |
| `log_rv20` | Même mesure sur 20 séances | Numerical |
| `log_rv60` | Même mesure sur 60 séances | Numerical |
| `downside20` | Part des carrés des rendements liée aux baisses sur 20 séances | Numerical |
| `signed5` | Moyenne pondérée des rendements sur 60 séances, demi-vie de 5 séances, normalisée par la volatilité EWMA | Numerical |
| `log_vix_lag1` | Logarithme du VIX retardé, converti en variance quotidienne | Numerical |

### Target Variable

Pour le rendement logarithmique $r_t=\log(P_t/P_{t-1})$, la cible est :

$$Y_{20,t}=\frac{1}{20}\sum_{h=1}^{20}r_{t+h}^2,\qquad \sigma_{20,t}=\sqrt{252Y_{20,t}}.$$

Y20 est un second moment non centré, utilisé comme proxy de la variance. Sa racine annualisée mesure l'amplitude des fluctuations futures.

### Data Types

Séries temporelles quotidiennes et variables numériques continues.

### Data Distribution

Sur l'échantillon de développement, l'asymétrie vaut −1,14 et l'excès de kurtosis 21,51. L'autocorrélation des rendements au carré (0,51 au premier retard) et le test ARCH-LM motivent les modèles de volatilité dynamique.

### Data Quality

Aucune clôture SPX ou VIX manquante sur les 2 512 séances du protocole principal. Le calendrier, les doublons et la positivité des niveaux sont contrôlés. Les rendements extrêmes sont conservés. Le VIX reconstruit avant son lancement sur SPX constitue une limite des extensions rétrospectives.

## 6. Data Preprocessing

1. Alignement SPX/VIX sur le calendrier NYSE et calcul des rendements logarithmiques.
2. Construction des variables historiques et de la cible Y20.
3. Conversion du VIX en variance quotidienne : $(VIX_{t-1}/100)^2/252$. Le retard garantit une convention prudente de disponibilité ; ses 30 jours calendaires ne correspondent pas exactement à 20 séances.
4. Transformations logarithmiques, standardisation des modèles linéaires sur l'apprentissage seul et correction de retransformation des modèles logarithmiques.
5. Purge des cibles non entièrement réalisées avant chaque réentraînement, afin d'éviter le data leakage.

## 7. Modeling Approach

### Chosen Models

- **Références :** RV20, EWMA brute et recalibrée, GARCH(1,1), VIX brut et recalibré.
- **Machine Learning :** Ridge direct, Ridge–EWMA, OLS, Random Forest et HistGradientBoosting (ces trois derniers sous forme hybride EWMA).
- **Extensions :** HAR, Ridge–GARCH, Ridge optimisé sous QLIKE, XGBoost et variantes avec/sans VIX.

Le Ridge direct apprend le logarithme de Y20 ; le Ridge hybride apprend le logarithme du rapport entre Y20 et une prévision de référence. Les arbres permettent de capter des relations non linéaires.

### Modeling Strategy

Validation chronologique de 2019 à 2021 (37 origines), puis test de 2022 à 2026. Réentraînement annuel à fenêtre croissante. Les hyperparamètres retenus sont alpha = 100 pour Ridge, 50 observations minimales par feuille pour Random Forest et 3 feuilles maximales pour HistGradientBoosting. Pas de validation croisée aléatoire.

L'évaluation principale comprend 61 origines espacées de 20 séances, sans chevauchement des cibles. Une grille quotidienne de 1 212 origines sert de contrôle de robustesse ; ses cibles se recouvrent.

**Principaux résultats Cboe (61 origines)**

| Modèle | QLIKE | MAE annualisée (points de %) |
|---|---:|---:|
| EWMA | 0,2982 | 4,65 |
| EWMA recalibrée | 0,3213 | 7,04 |
| GARCH | 0,2133 | 4,59 |
| VIX recalibré | 0,2033 | 4,67 |
| Ridge–EWMA sans VIX | 0,2319 | 5,23 |
| Ridge–EWMA avec VIX | 0,2160 | 4,99 |
| Ridge direct avec VIX | 0,2019 | 4,81 |
| OLS hybride avec VIX | 0,2094 | 4,88 |
| Random Forest avec VIX | 0,2201 | 4,40 |
| HistGradientBoosting avec VIX | 0,2262 | 4,29 |

- Le VIX réduit la QLIKE du Ridge–EWMA de 6,84 %. Le gain reste positif chaque année et sur la grille quotidienne. Son intervalle bootstrap descriptif est [0,0032 ; 0,0286].
- Le Ridge direct ne domine pas robustement le VIX recalibré. HistGradientBoosting obtient la meilleure MAE annualisée du principal, mais pas la meilleure QLIKE.
- Dans une expérience à support d'apprentissage commun, Ridge–GARCH avec VIX obtient 0,5930 contre 0,2256 pour Ridge–EWMA avec VIX. HAR bénéficie du VIX, tandis que XGBoost ne dépasse pas le VIX recalibré.
- Les études de profondeur (35 origines espacées et 711 quotidiennes) n'établissent pas de supériorité robuste d'une fenêtre particulière.
- Trois applications économiques sont étudiées : budget de risque SPX à 10 %, portefeuille SPY–cash et variance minimale SPY–BND–GLD. Les deux backtests tiennent compte des frais et délais d'exécution ; leurs intervalles de gain net contiennent zéro.

Les résultats restent rétrospectifs : les dates de test ont déjà été examinées. Voir les [comparaisons complémentaires](results/etudes_finales.json) et l'[étude de profondeur](results/profondeur_cboe.json).

### Evaluation Metrics

QLIKE mesure les erreurs relatives de variance et pénalise fortement les sous-estimations :

$$L(Y,\widehat Y)=Y/\widehat Y-\log(Y/\widehat Y)-1.$$

MAE et RMSE mesurent les erreurs absolues et quadratiques ; R² et R² relatif à EWMA les comparent à leurs références. La MAE annualisée facilite l'interprétation financière. Les différences de pertes sont évaluées par bootstrap par blocs, analyses annuelles et grilles complémentaires.

## 8. Project Structure

| Chemin | Contenu |
|---|---|
| `projet.ipynb` | Notebook principal |
| `run.py`, `sync_notebook.py` | Exécution et synchronisation |
| `src/`, `configs/` | Modèles, expériences et paramètres |
| `data/`, `results/` | Manifestes, résultats archivés et preuves |
| `presentation/` | Présentation finale |
| `tests/` | Tests automatisés |
| `requirements.txt`, `environment.yml` | Dépendances et environnement |

## 9. Installation

Cloner le dépôt complet. Le notebook est consultable sur GitHub sans les données originales. Pour l'exécuter localement dans un environnement Python 3.11 compatible :

```bash
python -m pip install -r requirements.txt
python run.py
```

Avec `DOSSIER_DONNEES = None`, le notebook consulte les résultats archivés sans réentraîner les modèles.

La reproduction exacte nécessite les captures originales autorisées dans `data/licencie/` et l'environnement Conda/OpenBLAS de référence (`environment.yml`, builds Apple Silicon). Une fois ces entrées disponibles :

```bash
python run.py --consolider-cboe data/licencie --sortie-consolidation reproduction_cboe
python -m pytest -o pythonpath=src -q
```

Le dossier de sortie doit être neuf. Les données sous licence ne sont pas redistribuées. Le registre de consolidation documente 123 tests réussis, sans assimiler ces tests à une preuve suffisante de reproduction sur données de marché.
