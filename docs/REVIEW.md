# Révision locale et highlights

Les événements proposés par Qwen-VL sont incertains. Cette interface hors ligne permet de les vérifier sur la vidéo, de corriger les identifiants, les types de tirs, les timestamps, de rejeter les faux positifs et d'ajouter les événements manqués. Elle ne modifie pas les propositions initiales.

    python review.py --events output/first/events.json --video output/first/annotated.mp4 --output output/first/review.html
    open output/first/review.html

Si le navigateur ne lit pas le codec MP4 produit par OpenCV, convertir la vidéo annotée, sans modifier la chronologie :

    brew install ffmpeg
    ffmpeg -i output/first/annotated.mp4 -c:v libx264 -pix_fmt yuv420p -movflags +faststart output/first/review_video.mp4
    python review.py --events output/first/events.json --video output/first/review_video.mp4 --output output/first/review.html

Exporter le fichier events.reviewed.json depuis la page et le placer dans output/first. Les changements ne sont pas enregistrés tant que le JSON n'est pas exporté. Il est possible de rouvrir le JSON corrigé en régénérant la page.

Pour calculer uniquement les statistiques confirmées :

    python actions.py report --events output/first/events.reviewed.json --detections output/first/detections.jsonl --output output/first/reviewed_report

Une confirmation humaine ne garantit pas que toutes les actions ont été trouvées. La révision complète des fenêtres est une étape distincte : ne cocher que les fenêtres entièrement vérifiées, y compris les actions oubliées.

Pour extraire les highlights de la vidéo originale, avec audio si présent :

    python highlights.py --video videos/match.mp4 --events output/first/events.reviewed.json --output output/first/highlights

Ajouter --player 7 pour limiter à un ID de tracking et --include-proposed pour des clips provisoires (non vérifiés). La vidéo originale doit avoir la même origine temporelle que la vidéo annotée. Les clips sont encodés en H.264 et le manifeste JSON conserve les événements et les timestamps. Ce script n'a pas encore été exécuté sur un vrai match.
