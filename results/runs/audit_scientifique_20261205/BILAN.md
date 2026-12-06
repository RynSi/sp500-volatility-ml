# Bilan d’audit local du 5 décembre 2026

L’audit part de la remise c5735b5, identifiée par le tag remise/finale-2026-12-05. Les valeurs de cette note sont destinées à l’étude locale du groupe. Elles rapprochent des preuves d’exécution existantes et les nouveaux diagnostics descriptifs sur leurs prévisions. Le [cours](../../../COURS_PROJET.md#26-audit-scientifique-du-5-décembre-2026) donne le protocole et les sources. Ce dossier est exclu de Git.

## Le résultat principal et sa dépendance temporelle

Le score QLIKE est une perte sans unité à minimiser. Le contraste garde les deux Ridge hybrides sur les mêmes dates, avec les mêmes variables de prix et la même pénalité. Il retranche la perte du modèle avec VIX à celle du modèle sans VIX. Un écart positif favorise l’ajout de VIX.

| Support | Origines | Gain de QLIKE moyen | Intervalle descriptif à 95 % |
|---|---:|---:|---|
| Principale, espacée de vingt séances | 61 | +0,015741 | [+0,003187 ; +0,028368], blocs circulaires de trois origines |
| Quotidienne, cibles chevauchantes | 1 212 | +0,014286 | [−0,000122 ; +0,028694], approximation normale avec HAC Bartlett à 19 retards |

Sur la grille principale, 37 dates favorisent l’ajout et 24 lui sont défavorables. Les deux gains moyens vont dans le même sens. L’intervalle quotidien inclut zéro, de peu. Le lag 19 couvre les retards auxquels deux cibles quotidiennes peuvent partager au moins un rendement. Les pertes peuvent rester liées au-delà par la persistance du risque et la réestimation annuelle. L’analyse est rétrospective. Elle motive l’usage du VIX comme information dans ce cadre. Elle ne confirme pas une supériorité du Ridge direct face au VIX recalibré.

Le fichier des prévisions utilisé a l’empreinte SHA256 1a397e42a112acfcf0e8a1d7fe3f406a05ab91a568863abcd2fac1b9fe383f8d. Les dates, maturités et marqueurs principaux concordent avec la [preuve de clés](../../../results/cles_historiques.json). Le [diagnostic local](diagnostics_archives.json) conserve l’écart-type HAC et le nombre de retards, les coefficients, les moments et les contrastes descriptifs de stress. Les cibles et prévisions proviennent du calcul archivé.

## Pourquoi le classement des arbres change avec le régime et la perte

La moyenne réalisée vaut 15,63 % de vol annualisée, avec une dispersion de 7,18 points sur les 61 dates. En stress, le prédicteur disponible à la date d’origine est une EWMA au-dessus du 75ᵉ percentile de l’apprentissage annuel. Le groupe de stress a 15 dates, le reste 46. La même partition sert à tous les modèles.

| Prévision | Écart-type de volatilité, en points | QLIKE stress | QLIKE hors stress |
|---|---:|---:|---:|
| EWMA | 7,11 | 0,2361 | 0,3185 |
| GARCH | 6,97 | 0,1849 | 0,2226 |
| VIX recalibré | 5,33 | 0,1045 | 0,2356 |
| Ridge hybride avec VIX | 5,93 | 0,1781 | 0,2286 |
| Ridge direct avec VIX | 5,60 | 0,1388 | 0,2225 |
| Forêt aléatoire avec VIX | 4,79 | 0,2824 | 0,2000 |
| Boosting scikit-learn avec VIX | 4,82 | 0,3211 | 0,2061 |

Le classement défavorable des arbres en QLIKE vient en partie des sous-estimations en stress. La forêt et le boosting ont chacun huit sous-estimations sur les quinze dates de stress. Leur contribution à la QLIKE moyenne de ce groupe vaut respectivement 0,2015 et 0,2347. Le VIX recalibré a cinq sous-estimations et une contribution de 0,0062. Hors stress, les deux modèles d’arbres font mieux que le VIX recalibré en moyenne. La forêt obtient aussi la plus petite erreur absolue annualisée sur l’ensemble de la grille. Une moyenne dans les feuilles peut réduire les extrêmes. La comparaison par régime documente ici une différence observée, sans identifier ce mécanisme comme unique cause.

Six transitions vers le régime élevé sont observées entre deux origines principales d’une même année. La variation médiane de variance prévue est de +13,72 % pour EWMA et +19,03 % pour GARCH. Elle vaut −0,70 % pour le VIX recalibré et −1,80 % pour le Ridge hybride avec VIX. Les modèles avec VIX ne montent que dans trois de ces six cas. La première grille est espacée de vingt séances. Le croisement de seuil EWMA ne date pas le début d’un choc. Une mesure VIX antérieure élevée peut donc abaisser la variation constatée au franchissement, sans que la prévision ait réagi plus tard.

Le coefficient du log VIX standardisé du Ridge hybride est positif aux cinq coupures. Il décrit l’ajustement relatif à EWMA à variables de prix fixées. Les moments historiques partagent des rendements et sont corrélés. Une lecture séparée des pentes en termes de mécanismes causaux serait fragile.

## L’essai réel XGBoost déjà disponible

Les dix ajustements de l’archive exploratoire se répartissent entre cinq années de XGBoost avec VIX et cinq de Ridge à pente du VIX variant autour de la médiane de l’apprentissage. XGBoost a trois feuilles maximum, 120 arbres, un pas de 0,05 et une Hessienne minimale de 30 par feuille. Les réglages sont fixés pour cet essai. Aucun XGBoost sans VIX n’a été ajusté dans cette archive.

| Méthode | QLIKE sur 61 | QLIKE quotidienne |
|---|---:|---:|
| VIX recalibré | 0,203359 | 0,241436 |
| Ridge hybride avec VIX | 0,216199 | 0,251615 |
| Random Forest avec VIX | 0,220248 | 0,259119 |
| Boosting scikit-learn avec VIX | 0,234373 | 0,266021 |
| XGBoost hybride avec VIX | 0,237963 | 0,267189 |
| Ridge avec seuil de pente VIX | 0,213719 | 0,250535 |

Changer la pente donne +0,002480 en QLIKE principale par rapport au Ridge hybride avec VIX. Le gain ne suffit pas pour rejoindre le VIX recalibré. XGBoost dégrade la QLIKE face au boosting scikit-learn dans cette exécution sur les deux grilles. Ces résultats ne suffisent pas pour juger l’ajout marginal du VIX *dans* XGBoost. L’archive séparée se trouve dans le dossier du projet sous output/exploration-modeles-spx-20261205. Son script, son protocole et ses prévisions de référence sont identifiés par empreinte dans resultats.json.

## Du score de variance à une décision de portefeuille

Le Ridge direct prévoit le niveau en utilisant notamment le VIX. Le témoin utilise une seule information implicite, avec un facteur de niveau appris sur le train. Les mêmes projections changent la taille d’une position SPY face au cash, ou la variance et les covariances de SPY dans un portefeuille de trois ETF. Le contraste est l’équivalent certain annualisé du Ridge moins celui du VIX recalibré. Un point de base représente 0,01 point de pourcentage annuel.

| Application | 61 décisions, du 5 janvier 2022 au 16 novembre 2026 | Incertitude et période défavorable |
|---|---|---|
| SPY–cash | +9,90 points de base annuels d’équivalent certain net. Le Sharpe après cash vaut 0,475 pour le Ridge et 0,464 pour le VIX. Volatilité réalisée de 8,93 % et 8,95 %. Les frais cumulés représentent 0,398 % et 0,364 % du capital initial. | [−32,40 ; +54,78] points de base. Retirer 2022 retourne le contraste à −7,64 points de base. |
| SPY–BND–GLD | −5,83 points de base d’équivalent certain net. Les poids diffèrent au seuil du protocole à 16 décisions sur 61. La richesse finale atteint 1,278 pour le Ridge et 1,281 pour le VIX, par unité investie. Le repère fixe 60/30/10 atteint 1,484 avec une volatilité annualisée de 11,44 % contre environ 7,61 % pour les deux portefeuilles optimisés. | [−18,84 ; +2,97] points de base. Retirer 2026 ramène le contraste à +0,78 point de base. |

Les deux résultats incluent les frais et les distributions selon le contrat d’exécution. L’écart d’erreur au budget de risque sur l’indice est distinct de ces deux tests. La conclusion est de garder le VIX recalibré comme témoin d’allocation. L’application montre la transformation de la prévision en poids et en richesse. L’avantage financier d’un modèle ML reste incertain. [Méthode économique](../../../COURS_PROJET.md#25-résultats-des-deux-backtests-de-marché) · [Preuve de reproduction](../../../results/reproduction_remise.json)

## Vérification et portée

- La reproduction complète du CLI historique a été exécutée dans une copie propre de la remise. Les sorties concordent avec l’exécution intégrale antérieure du notebook, hors secondes de chronométrage. Les 95 anciens tests passent.
- La nouvelle suite de 100 contrôles passe en copie propre sous Conda/OpenBLAS. Elle exécute du vrai XGBoost 2.1.1 en technique et les estimateurs OLS, Ridge et QLIKE. Le nouveau contrôle GARCH appelle un calibrateur de test et le vrai filtre. Le solveur réel est couvert par la reproduction de la remise.
- Le passage d’archives a exécuté 27 cellules de code et affiché 14 graphiques dans un noyau neuf, avec des gardes qui refusent les fits et le chargement du marché. Les dix diapositives et les trois blocs d’équations ajoutés au cours ont été inspectés dans une vue rendue locale.
- Les deux réponses SOFR publiables sont les seules nouvelles données brutes du dépôt. Leur présence permet de retrouver à l’octet près le flux SPY–cash lorsque les autres pièces exactes restent disponibles localement. Un fichier SOFR local corrompu est refusé.
- Les cinq études supplémentaires sont des protocoles et des chemins techniques. Aucun nouveau fit sur marché pour ces études. Les termes du fournisseur et le périmètre du reçu historique ne permettent pas d’établir le droit de les exécuter sur les captures SPX/VIX existantes. [Périmètre et accès](../../../data/README.md#obtenir-lautorisation-de-recalcul)

Le projet de remise soutient une question claire et un résultat mesurable sur des dates déjà consultées. Toute confirmation prospective doit rester distincte de l’audit. Une comparaison HAR avec et sans VIX serait le premier étalon supplémentaire si les données permettent son exécution.
