"""Interface de test : reconnaissance de billets FCFA.

Utilisation :
    pip install gradio torch torchvision pillow
    python app.py
Puis ouvrir http://127.0.0.1:7860 et glisser une ou plusieurs images.
Le fichier modele.pt doit être dans le même dossier que app.py.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import gradio as gr
from torchvision import models, transforms
from PIL import Image

CLASSES = ["1000", "10000", "2000", "500", "5000"]  # ordre d'ImageFolder
SEUIL = 0.5

transfo = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

net = models.mobilenet_v2(weights=None)
net.classifier[1] = nn.Linear(net.last_channel, 5)
net.load_state_dict(torch.load("modele.pt", map_location="cpu"))
net.eval()


def formater(valeur):
    return f"{int(valeur):,} F".replace(",", " ")


def predire_un(chemin):
    img = Image.open(chemin).convert("RGB")
    x = transfo(img).unsqueeze(0)
    with torch.no_grad():
        probas = F.softmax(net(x), dim=1)[0]
    conf, idx = probas.max(dim=0)
    scores = {formater(c): float(p) for c, p in zip(CLASSES, probas)}
    if conf.item() < SEUIL:
        verdict = "Reprends la photo"
    else:
        verdict = f"Billet de {formater(CLASSES[idx])}"
    return verdict, conf.item(), img


def predire(fichiers):
    """Prend une liste de fichiers, renvoie une galerie et un tableau de résultats."""
    if not fichiers:
        return [], []
    galerie, tableau = [], []
    for f in fichiers:
        chemin = f if isinstance(f, str) else f.name
        nom = chemin.replace("\\", "/").split("/")[-1]
        try:
            verdict, conf, img = predire_un(chemin)
            galerie.append((img, f"{verdict} ({conf:.0%})"))
        except Exception as e:  # image illisible (ex. GIF, format non géré)
            verdict, conf = f"Erreur : {e}", 0.0
        tableau.append([nom, verdict, f"{conf:.0%}"])
    return galerie, tableau


demo = gr.Interface(
    fn=predire,
    inputs=gr.File(
        file_count="multiple",
        file_types=["image"],
        label="Importer une ou plusieurs images de billets",
    ),
    outputs=[
        gr.Gallery(label="Images et prédictions", columns=4, height="auto"),
        gr.Dataframe(headers=["Fichier", "Résultat", "Confiance"], label="Résultats"),
    ],
    title="Reconnaissance de billets FCFA",
    description="Importe des images de billets BCEAO (500, 1 000, 2 000, 5 000, 10 000 F). "
                f"En dessous de {SEUIL:.0%} de confiance, le modèle répond « Reprends la photo ».",
    flagging_mode="never",
)

if __name__ == "__main__":
    demo.launch()
