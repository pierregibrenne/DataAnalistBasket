# Évaluer le moteur

Créer un fichier local ground_truth.json annoté à la main sur un match jamais utilisé pour entraîner les modèles. Exemple de structure (événement fictif) :

    {"events":[{"timestamp_ms":4000,"player_id":7,"action":"made_shot"}]}

Puis lancer :

    python evaluate.py --predictions output/events.json --truth ground_truth.json

Le programme calcule précision, rappel et F1 par type d'action et globalement. Chaque événement réel ne peut être apparié qu'une fois. L'option --require-player mesure aussi l'attribution si les identifiants prédits et annotés ont été alignés sur les mêmes joueurs. Sans alignement, les IDs ByteTrack sont seulement temporaires.

Annoter aussi les événements manqués et les passages difficiles. Ne pas évaluer seulement les extraits où le modèle a trouvé quelque chose. Garder les matchs de test séparés des matchs d'entraînement et de validation. Les scores ne mesurent pas encore la justesse du type de tir ou de la localisation.
