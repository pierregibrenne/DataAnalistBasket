# Entraînement du détecteur

Ne pas entraîner avant d'avoir établi les performances de la version générique sur des matchs réels. Utiliser uniquement des vidéos et images avec les droits nécessaires, annotées par exemple dans CVAT. Exporter le dataset en COCO, avec des dossiers train, valid et test, chacun contenant _annotations.coco.json et les images. Les matchs doivent être différents entre les ensembles. Classes : player, basketball, hoop et éventuellement referee.

    python training/train_detector.py --dataset datasets/basket --output models/basket-nano --validate-only

Une fois les annotations vérifiées et le matériel adapté :

    python training/train_detector.py --dataset datasets/basket --output models/basket-nano --epochs 10

Cette commande appelle le véritable entraînement RF-DETR. Un GPU adapté est recommandé; aucun entraînement n'a encore été exécuté. Tester le checkpoint produit, typiquement checkpoint_best_total.pth (nom selon version de RF-DETR), et utiliser uniquement des poids de confiance.

    python main.py --video videos/match.mp4 --model nano --weights models/basket-nano/checkpoint_best_total.pth

La taille du modèle doit correspondre à celle utilisée pendant l'entraînement. Les classes personnalisées sont lues depuis le modèle, pas inventées à partir des classes COCO. L'adaptateur normalise player en person et basketball en sports ball pour conserver le format de tracking. Le suivi du ballon, la calibration automatique et la réidentification restent à développer.

Documentation RF-DETR : https://rfdetr.roboflow.com/learn/train/

Pour Qwen-VL, préparer ensuite des séquences avec événements, acteur et timestamp validés. Un fine-tuning LoRA et son évaluation nécessitent un dataset réel; ils ne sont pas encore implémentés.
