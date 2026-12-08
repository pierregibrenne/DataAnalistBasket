# Prototype de détection réelle

Python 3.11 recommandé. Depuis la racine :

    python3 -m venv .venv
    source .venv/bin/activate
    python -m pip install -r requirements.txt
    mkdir -p videos
    python main.py --video videos/match.mp4 --model nano --max-frames 120 --stride 2

Placer une vraie vidéo autorisée dans videos/match.mp4. Le premier lancement télécharge les poids génériques. Vérifier l'espace disponible avant installation (PyTorch et modèles volumineux). Si MPS ne fonctionne pas, utiliser --device cpu.

Sorties : output/annotated.mp4, detections.jsonl, summary.json. Les personnes peuvent inclure des spectateurs; les identifiants sont temporaires. Pas encore de détection du panier, d'événements ni de statistiques automatiques. La vidéo de sortie est sans audio.

Tests indépendants des modèles : python -m pytest -q

Cette première version doit être validée sur une vidéo réelle avant de poursuivre. Les versions des dépendances sont des plages initiales à verrouiller après installation réussie.
