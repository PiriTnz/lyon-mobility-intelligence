# Indice exploratoire de priorité

L’indice sert à choisir les secteurs à examiner. Les données mesurent la couverture spatiale du réseau, la densité des points d’arrêt et les statuts PMR déclarés. Les rayons représentent une distance à vol d’oiseau. Toute décision de service ou d’investissement exige d’autres éléments, dont la population, les cheminements, les fréquences et les besoins des usagers.

### Calcul par IRIS

- **Couverture** $G_c = 1 - [a C_{300} + (1-a) C_{500}]/100$. Les deux pourcentages partagent un seul poids. Le paramètre (a) vaut 0,5 par défaut. Les tampons inclus dans les données Phase 2 intègrent les arrêts extérieurs.
- **Densité** $G_d = 1 - \min[1, \ln(1+d)/\ln(1+d_{90})]$, où (d) désigne les arrêts affectés par km². $d_{90}$ est le 90e percentile de la densité sur les 512 IRIS, soit 42,983 arrêts/km² pour cette version. Le plafond limite l’influence des IRIS très denses.
- **PMR** $G_p = (N+0{,}5U)/T$ si $T>0$, où (N) désigne les statuts négatifs, (U) les inconnus et (T) tous les arrêts affectés. Le coefficient 0,5 est le milieu d’un intervalle de scénarios. Les bornes utilisent respectivement $N/T$ et $(N+U)/T$. Un statut inconnu reste enregistré comme inconnu et ne compte jamais comme négatif dans les statistiques. La complétude vaut $100(1-U/T)$.
- **Indice** $I = 100 \sum w_j G_j / \sum w_j$. Les poids de référence couverture, densité et PMR valent respectivement 60, 20 et 20. L’utilisateur peut les modifier. La somme inclut les composantes actives. Une valeur de zéro arrêt indique une densité nulle. Pour ces IRIS, le PMR et sa complétude sont sans objet et son poids est redistribué au prorata des autres poids. La part PMR positive affichée parmi les statuts connus utilise $P/(P+N)$, avec une valeur manquante si le dénominateur est nul.
- **Fourchette** Le même calcul avec les bornes PMR donne un intervalle de scénarios dont le score central est le milieu. Sa largeur augmente avec le poids PMR et la part inconnue. Elle ne représente aucune probabilité et ne couvre pas les erreurs de localisation, l’état des équipements, la couverture réelle à pied ou les choix de poids. Un intervalle nul peut aussi indiquer un PMR inactif.
- **Classement** Le score le plus élevé a le rang 1. Les scores égaux prennent le même rang. Pour le calcul du recouvrement du décile supérieur, les ex æquo à la limite sont départagés par code IRIS croissant. Les valeurs structurelles absentes ou incompatibles avec les règles de Phase 2 déclenchent une erreur de validation.

### Corrélations et sensibilité

Les corrélations de rang de Spearman sont calculées avec les paires disponibles. Le fichier `decision_results/sensitivity.json` contient la matrice et le nombre de paires par cellule. Sur ces données, la corrélation entre couverture à 300 et 500 m est de 0,728. Celle entre couverture à 300 m et densité est de 0,705. La couverture est groupée et la densité reçoit un poids de 20 % pour limiter le double comptage. La densité reste utile pour distinguer le nombre de points d’arrêt affectés par surface de l’étendue couverte, notamment par des points voisins. Ces composantes conservent une dépendance statistique.

Les scénarios modifient séparément le poids de la couverture, de la densité, du PMR, ou la répartition entre rayons. Un scénario retire le PMR. Selon le scénario, la corrélation des rangs avec la référence est comprise entre 0,877 et 0,998. Entre 42 et 50 des 51 premiers IRIS restent dans le groupe de tête. Le déplacement individuel maximal atteint 296 places sans PMR. Les classements proches peuvent donc changer nettement et le choix des poids doit rester visible.

Sans poids PMR, le déplacement médian est de 48 places et 46 des 51 premiers IRIS restent dans le décile supérieur. Pré de L’Herbe passe du rang 154 au rang 450. Trois de ses quatre arrêts ont un statut PMR négatif et aucun statut n’est inconnu. La suppression des 15 points PMR et la redistribution des poids de couverture et de densité expliquent ce déplacement. Les cinq plus grands déplacements sont affichés dans « Méthode et données ».

La fiche IRIS indique aussi le meilleur et le pire rang possibles avec les poids actifs. Le meilleur rang compare la borne haute de l’IRIS aux bornes basses des autres. Le pire rang inverse ces bornes. Les rangs ex æquo suivent la même règle que l’indice. Le rang sans poids PMR est affiché séparément.

Les fichiers de résultat sont reproductibles avec `python decision.py`. Les indicateurs sources et la méthode géographique sont dans `phase2/`.

### Assistant local

Le code identifie le sujet et résout les codes IRIS à partir de la question et de la sélection. Il demande une précision en cas d’ambiguïté connue et refuse les demandes hors périmètre. Les outils en lecture seule utilisent les indicateurs Phase 2 et le scénario de poids actif. Chaque fait comporte une mesure, sa valeur, son unité, son périmètre, sa source et, si nécessaire, la raison de l’absence de valeur.

Ollama reçoit des noms d’outils autorisés et des identifiants de faits. Il propose l’outil et le fait à présenter en premier via un schéma JSON Pydantic. Il ne fournit aucune valeur chiffrée ni texte libre affiché. Le programme exécute l’outil autorisé, construit l’explication en français et recalcule les faits pour la validation finale. Une réponse incompatible peut être retentée une fois. En cas d’échec ou d’indisponibilité, la formulation déterministe prend le relais. Les journaux enregistrent les outils, tentatives invalides et indisponibilités sans recopier la question.

Cette architecture réduit l’exposition aux affirmations non étayées. Une interprétation erronée de la question reste possible, notamment si un nom court ressemble à un mot courant ou si plusieurs indicateurs sont demandés dans une seule question. Les résultats du banc d’essai sont dans `decision_results/evaluation.json`.
