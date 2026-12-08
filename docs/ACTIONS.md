# Reconnaissance d'actions et cartes de tirs (expérimental)

1. Exécuter d'abord main.py sur une vidéo de match autorisée. Garder la vidéo annotée et les détections du même traitement.
2. Vérifier RAM et disque : Qwen3-VL 2B est beaucoup plus volumineux que RF-DETR. Installer les dépendances facultatives seulement si les ressources le permettent.

    python -m pip install -r requirements-actions.txt
    python actions.py recognize --max-clips 1 --samples-per-second 2

Le modèle de base officiel Qwen est choisi comme point de départ. Le modèle Qwen2.5-VL-3B et ses dérivés ne sont plus la cible commerciale. Les poids sont téléchargés au premier lancement. L'option --model permet un modèle Qwen3-VL compatible. Les images sont échantillonnées dans de courtes fenêtres sans recouvrement, avec les IDs visibles; des actions aux frontières peuvent être manquées. Les IDs sont temporaires, pas des identités fiables. Les résultats sont des propositions, non des faits vérifiés. Pas de score de confiance inventé. Les réponses brutes et erreurs de format sont enregistrées.

    python actions.py report --include-proposed

Ce rapport est explicitement provisoire. Pour un rapport vérifié, corriger les événements dans output/events.json et mettre confirmed à true pour les événements validés, puis relancer report sans --include-proposed. Ne confirmer aucun doublon. Une action inconnue ou un joueur non attribué ne doit pas compter.

## Calibration et cartes

Créer un fichier local calibration.json (exemple fictif, remplacer toutes les coordonnées par celles du vrai terrain dans la vidéo) :

    {"image_points":[[100,200],[900,200],[950,650],[50,650]],
     "court_points":[[0,0],[28,0],[28,15],[0,15]],"length":28,"width":15}

Utiliser quatre points du sol non colinéaires dont les coordonnées métriques sont connues, idéalement davantage, et garder la caméra fixe. Les coordonnées sont projetées à partir du milieu du bord inférieur de la boîte du joueur, approximation des pieds.

    python actions.py report --calibration calibration.json --include-proposed

Sorties : statistics.json, positions.jsonl, player_ID_shots.png et player_ID_movement_heatmap.png. Les cartes montrent les positions projetées, pas la trajectoire 3D du ballon. La densité est calculée sur les observations, pas une mesure exacte du temps d'occupation. Les lignes du terrain sont simplifiées. Ne pas utiliser les cartes sans calibration vérifiée.

## Tests

    python -m pytest -q

Les tests unitaires ne valident pas la précision des modèles. Les deux inférences doivent encore être exécutées et évaluées sur des matchs réels. Vérifier les licences des modèles, poids et données avant commercialisation.
