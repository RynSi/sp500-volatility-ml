# Préparer l’oral à quatre — version Cboe

Dix diapositives, **9 min 20 s**, puis **3 à 5 minutes** de questions. Les quatre membres décrivent leurs contributions réelles.

| Membre | Diapositives | Durée | Fil conducteur |
|---|---:|---:|---|
| 1 | 1–3 | 2 min 05 | Question, données, observation des amplitudes |
| 2 | 4–5 | 2 min 10 | Variables, cible et modèles |
| 3 | 6–7 | 2 min 15 | Validation temporelle et résultats |
| 4 | 8–10 | 2 min 50 | Incertitude, profondeur et économie |

## Fil d’oral

**1 — Question, 30 s.** Un gérant cherche à dimensionner son exposition au risque. Nous prédisons la moyenne des carrés des vingt prochains rendements quotidiens de l’indice S&P 500. La comparaison principale garde le même Ridge hybride et lui ajoute une entrée issue des options : le VIX. Prévoir l’amplitude ne donne ni la direction du marché, ni un rendement attendu.

**2 — Données, 45 s.** SPX et VIX viennent désormais tous deux de Cboe. Le VIX utilise des options sur SPX : la cible garde donc cet indice de prix, hors dividendes. SPY n’est employé que pour une application de marché négociable. Le principal conserve le préfixe 2016, les 2 512 séances et les dates du protocole. Les archives FRED ne disparaissent pas. Sur le chevauchement, 30 clôtures SPX diffèrent ; le VIX coïncide. Le VIX est retardé d’une séance faute d’horodatage de réception. Une capture actuelle n’est pas une preuve de millésime historique.

**3 — Exploration, 50 s.** Les carrés retirent le signe et isolent l’amplitude. Comparer les autocorrélations des rendements et de leurs carrés sur le seul développement. Le diagnostic ARCH-LM à dix retards et les queues épaisses motivent la mémoire du risque. Ils ne prouvent pas qu’un modèle prédira mieux. Les diagnostics sont recalculés sur Cboe et leurs valeurs viennent de la même référence que les figures.

**4 — Ligne datée, 1 min 05.** À la clôture du 3 janvier 2022, calculer le rendement logarithmique par log du rapport de deux clôtures. Les moyennes des carrés à 5/20/60 séances mesurent trois horizons de mémoire. La part baissière rapporte l’énergie des baisses à l’énergie totale. La mémoire signée pondère 60 rendements avec demi-vie de 5 séances puis les normalise par l’EWMA. Le VIX retenu date du 31 décembre : diviser par 100, mettre au carré puis diviser par 252. La cible du 3 janvier porte du 4 janvier au 1er février. Le carré de rendement sur la diapo doit bien être un exposant 2.

**5 — Modèles, 1 min 05.** Ridge direct apprend log(Y20). Ridge hybride apprend log(Y20/EWMA). Après exponentielle, un facteur de Duan calculé sur le train corrige la retransformation. Le Ridge freine les coefficients instables des fenêtres corrélées. Le coefficient sélectionné vaut 100 dans le principal. RV20, EWMA, VIX brut et recalibré, GARCH, OLS, HAR, forêt et deux boostings apportent des témoins différents. L’ancre GARCH est une autre architecture que GARCH seul. Ridge QLIKE change l’objectif d’apprentissage, pas la définition de Y20.

**6 — Chronologie, 1 min 05.** Les 37 origines espacées de 2019–2021 sélectionnent 100/50/3 pour Ridge/forêt/HGB. Les réglages sont communs aux variantes prix et VIX ; les coefficients sont réestimés chaque année. Une cible doit finir strictement avant la coupure du train. Le 3 janvier 2022, la dernière cible admise finit le 31 décembre 2021. Moyennes, échelles et smearing se calculent sur ce train. Les 61 dates espacées restent principales ; les 1 212 quotidiennes partagent 19 rendements entre voisines. Dates déjà étudiées : pseudo-test rétrospectif, aucune validation prospective nouvelle.

**7 — Classement, 1 min 10.** En QLIKE, plus petit est meilleur. Ridge direct avec VIX donne 0,2019, contre 0,2033 pour le VIX recalibré. La forêt donne 0,2201, HGB 0,2262. HGB a la MAE annualisée la plus basse du principal, 4,29 points, sans dominer en QLIKE. HAR avec VIX est proche du VIX recalibré ; XGBoost ne le bat pas selon QLIKE. Sur les trains communs propres au test d’ancre, Ridge–GARCH avec VIX donne 0,5930, contre 0,2256 avec EWMA. Conserver cette dégradation. Son mécanisme causal n’est pas identifié par le seul score.

**8 — Contraste principal, 1 min.** Ajouter VIX au Ridge hybride ramène QLIKE de 0,23189 à 0,21602. Le gain est 0,01587, positif sur 37 des 61 dates. L’intervalle descriptif de bloc 3 est [0,00324 ; 0,02855]. Le bootstrap utilise des blocs contigus et des pertes appariées. Les sensibilités historiques à 2/3/6 origines sont conservées. L’intervalle ne quantifie pas une « part de chance » universelle ni le biais de sélection rétrospective.

**9 — Stabilité, 1 min 05.** Le gain VIX du Ridge hybride vaut 0,01587 en espacé et 0,01439 en quotidien. Le petit avantage du Ridge direct face au VIX recalibré s’inverse : 0,00144 puis −0,00409. La mémoire signée reste fragile au retrait de 2025. Les 29 diagnostics principaux de profondeur sont incertains sur 35 dates, avec 711 dates quotidiennes en sensibilité. Récence à taille égale, cadence de refit et combinaison de fenêtres sont intégrées. Les lots post-lancement et VIX rétrospectif sont distingués ; les intervalles simultanés à 5/10/15/20 ans comprennent zéro. Les détails et la puissance limitée sont dans le cours, pas cachés pour faire tenir les dix slides.

**10 — Économie et décision, 45 s.** Diviser la cible annuelle 10 % par la racine de 252 fois la variance prévue, puis borner le poids à [0,1]. Le budget SPX donne une erreur absolue de 2,658 points pour le VIX recalibré, 2,645 pour le Ridge direct. Ce n’est pas un profit. Les deux backtests réutilisent maintenant les prévisions Cboe, avec les mêmes flux, frais et 61 décisions : SPY–cash dimensionne le risque ; SPY–BND–GLD minimise la variance sous contraintes. Les deux intervalles de gain net contiennent zéro. Le VIX recalibré reste le repère ; aucune adoption sur la base de ces seuls résultats.

## Questions à préparer

**Pourquoi QLIKE et MAE classent-elles autrement ?** QLIKE compare les ratios cible/prévision et pénalise fortement la sous-estimation de variance. MAE annualisée mesure l’écart après racine et annualisation, en points de volatilité. Elles répondent à deux fonctions de coût différentes.

**Comment les arbres sont-ils construits ?** La forêt moyenne 150 arbres sur échantillons bootstrap, avec au moins 50 observations par feuille après sélection. HGB additionne 120 petits arbres, learning rate 0,05, trois feuilles maximum, sans early stopping. XGBoost utilise son constructeur gelé : 120 arbres à trois feuilles maximales, croissance par pertes sans limite directe de profondeur, learning rate 0,05, objectif carré sur le logarithme du ratio. Ces réglages ne sont pas tous optimisés : consulter la table du cours §5 et les véritables constructeurs du code. Leur complexité ne garantit pas une supériorité.

**Pourquoi GARCH Cboe et historique ont-ils deux solveurs ?** Même modèle, QML, bornes et trois départs ; la version Cboe utilise une boîte persistante avec gradients analytiques, l’archive FRED conserve SLSQP. Un écart avant/après GARCH ne peut donc pas être attribué à la source seule. Le diagnostic Accelerate historique reste archivé ; l’environnement de référence emploie OpenBLAS.

**Que fait l’optimisation de portefeuille ?** Minimiser wᵀΣw sous bornes et somme des poids égale à un. Les deux portefeuilles ont les mêmes corrélations, risques BND/GLD, contraintes et coûts. Seul le risque SPY issu du signal change. Des prévisions différentes peuvent conduire aux mêmes poids, notamment à une borne active. La première étape est donc de compter les décisions réellement différentes.

**Pourquoi pas une optimisation de rendement ou un stock-picking ?** Le modèle prévoit un second moment SPX, aucune espérance de rendement individuelle. Ajouter un rendement attendu ou des actions serait une expérience différente. Le mandat gelé teste seulement la conversion d’une prévision de risque en décision sous contraintes.

**Une meilleure QLIKE suffit-elle à gagner ?** Non. Exécution retardée, distributions, cash, dérive des poids, frais autofinancés et liquidation changent le résultat. Les gains sont jugés après frais avec un équivalent certain et des intervalles par blocs. Le protocole est exploratoire et ne garantit ni alpha ni profit.

**Que n’a-t-on pas exécuté ?** A20 est un ajout implémenté et testé sans score de marché ; la courbe implicite reste un protocole. Les études de développement H4/H13 sont des archives, aucune nouvelle activation. Ces travaux ne doivent pas apparaître comme nouvelles expériences Cboe abouties.

[Formules et guide complet](../COURS_PROJET.md) · [Données et reproduction](../data/README.md) · [Référence active](../results/cboe_principal.json)
