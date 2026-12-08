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

## V0.7 — Court region and stable tracking

Open court_editor.html in a browser, choose the local video, pause and click the visible playable-area polygon. Add keyframes as needed with the same ordered vertices, export court-region.json to the project folder. Use a single keyframe only for fixed cameras; panning needs multiple keyframes and hard cuts need separate clips. This is a manually supplied mask, not automatic court detection or homography. Foot points outside the mask are excluded from tracking, with a small tolerance. Referees on the court still need a specialized detector.

    python main.py --video match.mp4 --output output/v07 --device mps --ball-tiles --tile-interval 4 --court-region court-region.json --max-frames 120
    python compare_runs.py output/premier-test output/v07

The new ball selector emits at most one observed candidate per frame or none; all candidates are retained in ball_candidates.jsonl. New tracks require confidence >= .30 by default; continuity and scale constrain later candidates. It may still select the wrong ball or miss the real one. Tile searches run at most once per four processed frames by default; --tile-interval 1 restores the old search frequency, and a higher interval can reduce compute at the cost of recall. Team labels are locked after repeated compatible observations and remain unknown until confirmed; wrong initial assignments cannot be corrected automatically in this version. Motion prediction helps short-gap stitching but is not learned ReID. compare_runs.py compares output counts and speed, not true precision/recall. Hoop/referee/jersey OCR and action recognition need separate labeled evaluation and are not solved by this change.
