# Vérification de la remise SPX du 5 décembre 2026

Deux copies de la mission ont été lues, avec le même SHA256 92ecd224f5580c5f8ffafda48d57c388adb46b991c727c790ebb08643fc3462c. La version consolidée 21f455d2331531ab3f7e75e66a537fb1c2514d24 est visible sur main du dépôt du groupe et sur la branche d’audit. Le tag de remise historique désigne toujours c5735b5. Le fork officiel était encore à cc3957b au dernier contrôle.

## Contrôle par exigence

| Exigence de la mission | Exécution | Preuve |
|---|---|---|
| 1. Dépôt, droits et intégrité | Les corrections documentaires locales ont été reprises. L’intégration distante est un fast-forward et le laboratoire a été utilisé en lecture seule. | SHA GitHub, tag historique, inventaire réel des données. |
| 2. Données et reproduction | Les deux captures SOFR sont publiées avec attribution. Les trois captures SPX/VIX, les exports ETF et leurs pièces d’accès restent locaux. La consultation sans capture réussit. La prévision seule accepte le dossier minimal dans le notebook. | README des données, preuve de remise, suite en copie propre. |
| 3. Longueur du train | La purge passe de 13 à 12 origines 2023, pour 35 dates principales et 711 quotidiennes d’évaluation. Zéro fit de marché de fenêtres. | Contrôle indépendant des clés et tests. La cible du 29 décembre mûrit le 30 janvier, après la coupure du 2 janvier. |
| 4. Comparaisons de modèles | Les cinq autres comparaisons prévues sont raccordées et vérifiées en technique. Zéro nouveau fit de marché faute d’une capture qui couvre ces nouveaux ajustements. L’essai distinct fixe XGBoost avec VIX et le Ridge à pente variable conservent leurs dix fits d’origine. | Registre des études, tests et archive d’exploration. |
| 5. Notebook et cours | 25 cellules exécutées et 15 figures enregistrées en consultation depuis une copie propre. Les chemins de recalcul sont éprouvés techniquement. Quatre nouveaux blocs du cours ont été composés et inspectés. | Notebook publié, contrôle Jupyter, formules rendues hors ligne. |
| 6. Économie et oral | Budget SPX et deux backtests réellement valorisés avec prévisions figées. Les trois sorties sont identiques à l’exécution archivée du notebook et au CLI final. Dix diapositives inspectées et oral de 9 min 20. | JSON locaux de ce dossier, preuve de remise et PDF publié. |
| 7. Validation et publication | 104 tests passés, zéro échec et zéro test ignoré dans la suite finale. 264 liens locaux contrôlés. Les blobs GitHub du notebook, du PDF et du SOFR concordent avec la version locale. | results/verification_finale.json et commit distant. |
| 8. Audit scientifique | Reconstitution indépendante de Y20 et de la QLIKE, vérification de la purge, contrôle des effets de centrage et rapprochement des résultats de portefeuille. La reproduction complète du ML sur marché est celle de l’ancienne remise. | controle_scientifique.json et preuve historique. |

## Accès à l’indice

Les requêtes sur SPX en 2012 et 2026 et sur VIX en 2026 ont renvoyé 403 chez Massive. Sur Tiingo, SPY identifie bien le fonds SPDR, le symbole SPX a renvoyé Spenda Limited, et VIX a renvoyé 404. Le reçu local original correspond aux empreintes et à l’accord de travail historique mais ne comporte pas de droit tiers. Aucun export institutionnel de l’indice de prix couvrant le nouveau calcul n’a été trouvé. Aucun reçu n’a été fabriqué. Aucune hypothèse de gain lié à la longueur du passé, à HAR ou à un nouvel objectif d’apprentissage n’est considérée comme tranchée.

## Résultats locaux de la finalisation

Le diagnostic descriptif sur 1 200 origines mûres du développement donne une corrélation de 0,999313 entre l’amplitude annualisée associée à Y20 et l’écart-type annualisé centré au dénominateur 20. L’écart moyen et moyen absolu est de 0,365336 point. Le maximum est de 4,977166 points. Les trois plus grands écarts commencent aux origines du 12, du 21 et du 24 février 2020. Ce diagnostic compare deux mesures calculées sur les mêmes fenêtres. Il ne prouve aucun avantage prédictif.

Le contrôle indépendant de la ligne du 3 janvier 2022 retrouve sa cible au 1er février et la QLIKE moyenne en calcul explicite retrouve 0,21619881731328125 pour le Ridge hybride avec VIX.

Les deux valorisations de marché donnent 61 décisions et 1 220 intervalles chacune. Sur SPY–cash, l’équivalent certain du Ridge direct face au VIX recalibré est supérieur de 9,90 points de base annuels. Sur SPY–BND–GLD, il est inférieur de 5,83 points de base. Les deux intervalles incluent zéro et les signes changent au retrait d’années. La présentation montre le budget de risque SPX, qui est diffusé dans le dépôt et dont l’incertitude est expliquée.

## Audit de la version effectivement publiée

Le second clone GitHub a téléchargé `86723181f1058651dc6c7805aede4e4f0a9b69b1`. Le commit corrige les anciens chemins du notebook, distingue la branche de remise du tag historique et actualise les preuves. Les moteurs, configurations, captures SOFR et dix diapositives sont identiques au commit qui le précède. Le registre affiché dans le notebook a été obtenu par une nouvelle exécution des cellules.

- Le notebook public a exécuté 25 cellules et reproduit exactement ses 15 images et ses sorties enregistrées. Les 15 graphiques ont été inspectés. Le parcours de marché a exécuté les 25 cellules et produit 16 graphiques en mémoire. Aucun notebook contenant les résultats privés n’a été enregistré.
- `python run.py --tout DOSSIER` et le notebook ont exécuté séparément la reproduction complète sur les captures d’origine. Les six blocs JSON concordent exactement après exclusion des durées par année. Le CSV historique des prévisions retrouve `1a397e42a112acfcf0e8a1d7fe3f406a05ab91a568863abcd2fac1b9fe383f8d`. Le flux SPY–cash retrouve `319bdc9847a4c05d617d0231760b96775349749ffd110ff70f3efa7a363e5e56`.
- `python run.py --recalculer --donnees DOSSIER/raw --autorisation DOSSIER/autorisation.json` retourne les mêmes métriques principales, preuves, coupures et clés de prévision. `--tout` avec un dossier absent s’arrête avec code 2 et inventaire des pièces, sans sortir de résultat.
- La suite réussit 104 tests, zéro échec et zéro test ignoré dans le clone du commit publié. Les 266 liens locaux aboutissent. Les références Git distantes des deux tags historiques sont inchangées. Le transfert des seuls chemins documentés vers un clone du fork `cc3957b` a été testé localement. Le fork distant reste au projet de départ.
- Les six nouvelles comparaisons restent à zéro fit de marché. Les réestimations de reproduction répètent le protocole historique et confirment sa fidélité numérique. Le dossier public permet la consultation. Pour le recalcul exact, le professeur a besoin d’accéder aux captures originales et aux manifestes de la partie économique.
