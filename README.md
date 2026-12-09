# Travaux pratiques — Master ISI S3

Ce dépôt regroupe des travaux pratiques, notebooks, scripts et jeux de données utilisés pendant le semestre 3 du Master ISI. Les notebooks sont au format Jupyter (`.ipynb`) et les scripts sont principalement écrits en Python.

## Organisation

| Dossier | Contenu |
| --- | --- |
| `DL/` | Deep Learning : réseaux récurrents (RNN, LSTM, GRU) et jeux de données associés. |
| `DMAA/` | Data Mining et analyse : analyse de sentiments, embeddings, classification audio, comparaison vidéo et recommandation. Comprend notamment les données ESC-50, MovieLens et IMDB. |
| `IAD/` | Intelligence artificielle distribuée : travaux pratiques et démonstrations d’architectures multi-agents. |
| `Qmt/` | Travaux pratiques et notebooks du module QMT. |
| `RAG/` | Travaux liés au RAG (Retrieval-Augmented Generation). |

Les jeux de données peuvent être volumineux. Certains sont fournis sous forme d’archives (`.zip`) ; consultez les notebooks correspondants pour connaître leur utilisation et leur éventuelle préparation.

## Prérequis

- Python 3
- Jupyter Notebook ou JupyterLab pour exécuter les notebooks
- Les bibliothèques Python requises par chaque travail pratique

Les dépendances peuvent varier d’un dossier à l’autre. Consultez les imports au début du notebook ou du script concerné et installez les bibliothèques manquantes dans un environnement virtuel.

## Démarrage

Depuis la racine du dépôt, lancez Jupyter :

```bash
python -m pip install notebook
python -m notebook
```

Ouvrez ensuite le notebook du TP souhaité. Les chemins vers les données sont généralement relatifs au dossier du TP ; exécutez le notebook en respectant son emplacement.

## Remarques

- Les résultats peuvent différer selon les versions des bibliothèques, le matériel disponible et les paramètres d’exécution.
- Les données incluses dans le dépôt sont destinées aux exercices correspondants. Respectez les licences et conditions d’utilisation des jeux de données d’origine.
