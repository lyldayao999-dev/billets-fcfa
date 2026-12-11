# Reconnaissance de billets FCFA sur photo

Projet du test pratique QuanTech (stage IA). L'application reconnaît la valeur d'un billet BCEAO (500, 1 000, 2 000, 5 000, 10 000 F) à partir d'une photo. Si le modèle n'est pas assez sûr, elle répond « Reprends la photo ».

## Lancer le projet

1. Installer les dépendances : `pip install -r requirements.txt`
2. Se placer dans le dossier du projet (là où se trouve `modele.pt`) et lancer : `python predire.py exemples/photo.jpg`

Exemples de sortie : `Billet de 5 000 F` ou `Reprends la photo`.

## Contenu du dépôt

- `predire.py` : script de prédiction
- `modele.pt` : poids du modèle entraîné
- `Reconnaissance_de_Billets.ipynb` : notebook (données, augmentation, entraînement, évaluation)
- `RESULTATS.md` : résultats et analyse des erreurs
- `SOURCES.md` : origine des images
- `exemples/` : quelques photos pour tester

## Choix du modèle

MobileNetV2 pré-entraîné sur ImageNet (transfer learning) : la base est gelée et seule la dernière couche (5 sorties) est entraînée. Raisons : très peu de données (9 images d'entraînement par billet), modèle léger adapté à un usage sur téléphone, entraînement rapide. Je n'ai pas comparé d'autres modèles, faute de temps.

Les images sont augmentées à l'entraînement (recadrage, rotation, luminosité, perspective, flou) pour réduire l'écart entre des images du web de faible qualité et de vraies photos de téléphone.

## Données et limites (important)

- Je n'ai pas pu photographier de vrais billets : les images viennent du web (voir `SOURCES.md`), ce qui ne respecte pas la consigne des 30 photos par billet.
- Seuls les billets de la série BCEAO (Afrique de l'Ouest) sont visés. Certaines images contiennent la mention « SPECIMEN » ou un filigrane de banque d'images.
- Jeu d'entraînement : 9 images par billet. Jeu de test : 3 images par billet, mises de côté avant l'entraînement et évaluées une seule fois.
- Les images sont de petite taille et de qualité inégale. Les résultats sur de vraies photos de téléphone seront probablement moins bons.
- Avec 15 images de test, le taux de réussite est peu fiable statistiquement.

## Pistes d'amélioration

Collecter 30 photos par billet avec un téléphone, varier fonds et lumières, dégeler les dernières couches (fine-tuning), comparer avec d'autres modèles.