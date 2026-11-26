# TP Architecture Transformer

- **EMSI Casablanca** – 5IAD, groupe G2
- **Réalisé par :** Aya Khalil
- **Encadrant(e) :** Nom de ton prof
- **Date :** 26/11/2026

## Objectif du TP

Ce TP a pour but de comprendre et d'implémenter l'architecture Transformer (mécanisme d'attention, encodeur, décodeur) et de l'appliquer à différents cas d'usage : modélisation de langage et prédiction de séries temporelles.

## Contenu du dépôt

| Fichier | Description |
|---|---|
| `Architecture_transformer.ipynb` | Notebook principal : implémentation, entraînement et évaluation des modèles |
| `mini_bert.pt` | Poids du Mini-BERT (encodeur Transformer) |
| `mini_gpt.pt` | Poids du Mini-GPT (décodeur Transformer, génération autoregressive) |
| `energy_transformer.pt` | Poids du Transformer entraîné sur des données énergétiques (séries temporelles) |
| `transformer_168.pt` | Poids du Transformer avec une fenêtre d'entrée de 168 pas de temps |

## Architectures implémentées

- **Mini-BERT** : encodeur Transformer bidirectionnel.
- **Mini-GPT** : décodeur Transformer avec masque causal.
- **Energy Transformer** : Transformer adapté à la prévision de séries temporelles.
- **Transformer (fenêtre 168)** : variante utilisant 168 pas de temps en entrée.

## Prérequis

- Python 3.9+
- PyTorch
- NumPy, Pandas, Matplotlib
- Jupyter Notebook ou JupyterLab

```bash
pip install torch numpy pandas matplotlib jupyter
```

## Exécution

1. Cloner le dépôt :
   ```bash
   git clone https://github.com/Aya-khalil167/Architecture_Transformer-main.git
   cd Architecture_Transformer-main
   ```
2. Lancer Jupyter :
   ```bash
   jupyter notebook Architecture_transformer.ipynb
   ```
3. Exécuter les cellules dans l'ordre.

Pour charger un modèle déjà entraîné :

```python
import torch

state_dict = torch.load("mini_gpt.pt", map_location="cpu")
model.load_state_dict(state_dict)  # model = instance de la classe définie dans le notebook
model.eval()
```

## Résultats

[Ajouter ici vos résultats : loss finale, métriques (MAE, RMSE...), exemples de texte généré, courbes.]

## Auteur

**Aya Khalil** – Étudiante ingénieure en IA & Data, EMSI Casablanca
GitHub : [@Aya-khalil167](https://github.com/Aya-khalil167)
