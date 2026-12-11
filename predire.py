"""Usage : python predire.py photo.jpg

Affiche la valeur du billet, ou « Reprends la photo » si le modèle
n'est pas assez sûr (confiance inférieure au seuil).
"""
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models, transforms
from PIL import Image

# Ordre alphabétique des dossiers d'entraînement (ImageFolder) : à ne pas changer
CLASSES = ["1000", "10000", "2000", "500", "5000"]
SEUIL = 0.5

# Même prétraitement qu'au test : taille 224x224 et normalisation ImageNet
transfo = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

# MobileNetV2 avec une dernière couche à 5 sorties, puis chargement des poids entraînés
model = models.mobilenet_v2(weights=None)
model.classifier[1] = nn.Linear(model.last_channel, 5)
model.load_state_dict(torch.load("modele.pt", map_location="cpu"))
model.eval()

if len(sys.argv) < 2:
    print("Usage : python predire.py photo.jpg")
    sys.exit(1)

try:
    img = Image.open(sys.argv[1]).convert("RGB")
except FileNotFoundError:
    print(f"Fichier introuvable : {sys.argv[1]}")
    sys.exit(1)

x = transfo(img).unsqueeze(0)  # ajoute la dimension « lot » : une seule image

with torch.no_grad():
    probas = F.softmax(model(x), dim=1)[0]  # sorties converties en probabilités
conf, idx = probas.max(dim=0)               # probabilité la plus forte et sa classe

if conf.item() < SEUIL:
    print("Reprends la photo")
else:
    valeur = int(CLASSES[idx.item()])
    print(f"Billet de {valeur:,} F".replace(",", " "))
