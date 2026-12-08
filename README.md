# DataAnalistBasket

Moteur Python local d'analyse vidéo de basketball amateur. Objectif : statistiques individuelles, cartes de tirs et API commerciale. Pas de résultats simulés en production.

## Feuille de route

1. Détection RF-DETR réelle, lecture vidéo, export des détections et vidéo annotée.
2. Suivi ByteTrack : identifiants temporaires, gestion des occultations, équipes et réidentification.
3. Reconnaissance d'actions Qwen-VL sur clips, attribution à un joueur, validation et déduplication.
4. Statistiques déterministes, calibration du terrain, cartes de tirs, heatmaps et highlights.
5. Dataset autorisé, annotation, fine-tuning, évaluation sur matchs distincts.
6. API asynchrone, stockage, application mobile, RGPD et contrôle des licences.

Critère du premier MVP : sur de vraies vidéos, identifier les joueurs et leurs tirs, mesurer les événements manqués et les fausses détections. Ne pas confondre prototype et produit validé.

Les vidéos et poids de modèles ne doivent pas être publiés dans Git. Le dépôt est actuellement public : ne pas y déposer de données personnelles ou de secrets.

## Utilisation du prototype

- [Détection et suivi vidéo](QUICKSTART.md)
- [Reconnaissance d'actions, statistiques et cartes](docs/ACTIONS.md)

Les événements Qwen-VL sont des propositions non vérifiées. Les rapports provisoires et validés sont distincts. Aucune performance sur match réel n'est revendiquée.

## Analyse de bout en bout

Après installation des dépendances facultatives de reconnaissance :

    python analyze_match.py --video videos/match.mp4 --output output/first --max-frames 120 --max-clips 1

Les statistiques sont provisoires. Ne pas les utiliser en compétition sans validation. Voir aussi [Évaluation](docs/EVALUATION.md) et [Entraînement](docs/TRAINING.md).

## Révision humaine et apprentissage

- [Interface locale et highlights](docs/REVIEW.md)
- [Préparation du dataset et fine-tuning LoRA](docs/TRAINING.md)

Les corrections sont exportées localement. Les fenêtres entièrement révisées peuvent servir à préparer un dataset multi-image Qwen-VL. L'entraînement LoRA nécessite actuellement CUDA et n'a pas encore été exécuté.

## Modèles commerciaux et suivi expérimental

Qwen3-VL-2B remplace Qwen2.5-VL-3B. Voir [licences](docs/LICENSES.md) et [tracking amélioré](docs/TRACKING.md). Les identités et équipes restent des estimations. Les tests de précision sur match réel sont indispensables.
