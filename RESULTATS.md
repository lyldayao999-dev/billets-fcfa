# Résultats

## Évaluation sur le jeu de test (15 images, évaluées une seule fois)

Taux de bonnes réponses : **66,7 %** (10 sur 15). Le hasard donnerait 20 % avec 5 classes.

Matrice de confusion (lignes = vraie valeur, colonnes = prédiction) :

|            | 1000 | 10000 | 2000 | 500 | 5000 |
|------------|------|-------|------|-----|------|
| **1000**   | 3    | 0     | 0    | 0   | 0    |
| **10000**  | 1    | 1     | 0    | 0   | 1    |
| **2000**   | 0    | 0     | 3    | 0   | 0    |
| **500**    | 2    | 0     | 0    | 0   | 1    |
| **5000**   | 0    | 0     | 0    | 0   | 3    |

Précision et rappel par billet :

| Billet | Rappel | Précision |
|--------|--------|-----------|
| 1 000  | 3/3 = 100 % | 3/6 = 50 % |
| 10 000 | 1/3 = 33 %  | 1/1 = 100 % |
| 2 000  | 3/3 = 100 % | 3/3 = 100 % |
| 500    | 0/3 = 0 %   | aucune prédiction |
| 5 000  | 3/3 = 100 % | 3/5 = 60 % |

Les billets de 1 000, 2 000 et 5 000 sont bien reconnus. Les billets de 500 et de 10 000 posent problème, et le modèle prédit trop souvent 1 000 et 5 000.

## Entraînement

40 époques, optimiseur Adam (lr = 1e-3), seule la dernière couche est entraînée. Perte moyenne : 1,30 (époque 5) puis 0,53 (époque 40). Un premier essai de 10 époques (perte finale 0,96) était insuffisant.

## Seuil de confiance

Seuil : 0,5. Sur le test, les 5 erreurs ont une confiance de 0,43 ou moins : le script répond donc « Reprends la photo » pour elles. Ce seuil a été choisi à partir de ces mêmes données de test : il est optimiste et doit être confirmé sur de nouvelles photos.

## Trois erreurs expliquées

1. `500/13.jfif` : 500 prédit 5 000 (confiance 0,25). [Ce que je vois sur l'image : taille, flou, face du billet, fond...]
2. `500/14.jpg` : 500 prédit 1 000 (confiance 0,43). [Explication]
3. `10000/10000_12.jfif` : 10 000 prédit 1 000 (confiance 0,30). [Explication]

Cause générale probable : très peu d'images d'entraînement par billet (9) et images de petite taille.

## Limites

Avec 15 images de test, chaque erreur coûte 6,7 points : ces chiffres sont indicatifs. Les images viennent du web et non de photos de téléphone.
