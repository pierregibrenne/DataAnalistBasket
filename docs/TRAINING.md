# Entraînement du détecteur

Ne pas entraîner avant d'avoir établi les performances de la version générique sur des matchs réels. Utiliser uniquement des vidéos et images avec les droits nécessaires, annotées par exemple dans CVAT. Exporter le dataset en COCO, avec des dossiers train, valid et test, chacun contenant _annotations.coco.json et les images. Les matchs doivent être différents entre les ensembles. Classes : player, basketball, hoop et éventuellement referee.

    python training/train_detector.py --dataset datasets/basket --output models/basket-nano --validate-only

Une fois les annotations vérifiées et le matériel adapté (installer d'abord l'extra d'entraînement) :

    python -m pip install 'rfdetr[train]>=1.8,<1.9'

    python training/train_detector.py --dataset datasets/basket --output models/basket-nano --epochs 10

Cette commande appelle le véritable entraînement RF-DETR. Un GPU adapté est recommandé; aucun entraînement n'a encore été exécuté. Tester le checkpoint produit, typiquement checkpoint_best_total.pth (nom selon version de RF-DETR), et utiliser uniquement des poids de confiance.

    python main.py --video videos/match.mp4 --model nano --weights models/basket-nano/checkpoint_best_total.pth

La taille du modèle doit correspondre à celle utilisée pendant l'entraînement. Les classes personnalisées sont lues depuis le modèle, pas inventées à partir des classes COCO. L'adaptateur normalise player en person et basketball en sports ball pour conserver le format de tracking. Le suivi du ballon, la calibration automatique et la réidentification restent à développer.

Documentation RF-DETR : https://rfdetr.roboflow.com/learn/train/



## Qwen-VL : préparation et entraînement LoRA expérimental

Réviser les événements avec review.py, y compris les actions manquées. Cocher uniquement les fenêtres intégralement vérifiées. Préparer un manifeste JSON local (exemple fictif, compléter avec plusieurs matchs distincts) :

    [
      {
        "match_id":"match-001",
        "split":"train",
        "video":"output/match1/annotated.mp4",
        "detections":"output/match1/detections.jsonl",
        "raw":"output/match1/recognition_raw.jsonl",
        "events":"output/match1/events.reviewed.json"
      }
    ]

Les chemins sont relatifs au dossier du manifeste. Fournir des matchs distincts pour train et valid, idéalement aussi test. Le programme reconstruit les images annotées aux timestamps échantillonnés, normalise les événements et exclut les fenêtres non validées. Les actions trop éloignées d'une frame ou associées à un ID non visible sont signalées dans dataset_summary.json et la fenêtre est écartée. Une fenêtre négative (aucun événement) doit aussi avoir été vérifiée. Le dataset n'est pas une annotation automatique.

    python -m training.prepare_actions --manifest match_manifest.json --output datasets/actions-v1
    python -m training.train_actions --dataset datasets/actions-v1 --output models/actions-v1 --validate-only

Sur une machine CUDA disposant de suffisamment de VRAM :

    python -m pip install -r requirements-training.txt
    python -m training.train_actions --dataset datasets/actions-v1 --output models/actions-v1 --max-steps 1

Le test d'un seul pas vérifie la faisabilité matérielle, pas la qualité. Utiliser un nouveau dossier pour un véritable entraînement sans --max-steps 1. Le code masque les tokens du prompt et entraîne des adaptateurs LoRA sur les projections d'attention du modèle de langage; la vision reste gelée. Le batch est de 1 et les images sont redimensionnées pour limiter la mémoire. L'entraînement n'a pas été exécuté à ce stade.

Pour utiliser l'adaptateur (avec PEFT installé) :

    python actions.py recognize --video output/first/annotated.mp4 --detections output/first/detections.jsonl --output output/adapter-test --adapter models/actions-v1/adapter

Les anciens adaptateurs Qwen2.5-VL ne sont pas compatibles. Le modèle de base doit correspondre à celui utilisé pendant l'entraînement. Comparer les résultats au modèle original sur un match jamais vu. Références : https://huggingface.co/docs/transformers/en/model_doc/qwen3_vl et https://huggingface.co/docs/trl/main/training_vlm_sft.

Ne pas publier le manifeste, les images ou les vidéos. Contrôler les droits de chaque jeu de données et les licences du modèle avant exploitation commerciale.
