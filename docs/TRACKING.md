# Suivi expérimental

    python main.py --video videos/match.mp4 --output output/track-test --model small --ball-tiles --max-frames 120

Le seuil du ballon est indépendant (--ball-threshold .15 par défaut), ce qui peut augmenter les faux positifs. --ball-tiles lance jusqu'à quatre prédictions supplémentaires sur des zones recouvrantes si aucun ballon n'est détecté avec une confiance suffisante. Les boîtes sont reprojetées et dédupliquées. Ce ne sont que des candidats visuels; aucune position n'est inventée. Comparer les résultats et le temps de calcul sur un vrai match avec/sans cette option.

ByteTrack conserve plus longtemps les pistes perdues. Une couche prudente peut relier des IDs récemment fragmentés (apparence du maillot + déplacement, avec rejet des cas ambigus). Elle ne constitue pas un véritable modèle ReID et ne garantit pas l'identité après longue occultation. Le JSONL conserve raw_track_id et track_id.

Le regroupement automatique en deux couleurs utilise les zones de torse de pistes stables, lorsque deux groupes distincts apparaissent. Les équipes sont provisoires, les personnes ambiguës ont team_id=null. Les spectateurs, arbitres, changements de lumière et maillots proches peuvent perturber le classement. Les numéros 1/2 sont des labels locaux, pas des équipes nommées. Vérifier visuellement. Les détections génériques COCO ne distinguent pas toujours le ballon de basket des autres ballons.

## Tests d'exécution des vrais poids

    python smoke_models.py detector
    python -m pip install -r requirements-actions.txt
    python smoke_models.py qwen

Ces tests téléchargent les vrais poids et exécutent les modèles sur des entrées synthétiques minimales uniquement pour contrôler l'installation et le pipeline. Ils ne mesurent pas la précision sur le basket. Le workflow Real model smoke lance les deux tests sur CPU. Le workflow Unit tests ne charge aucun modèle.
