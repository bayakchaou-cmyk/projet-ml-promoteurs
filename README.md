# Prédiction de promoteurs humains par machine learning

Classification de séquences d'ADN (promoteur non-TATA vs non-promoteur)
avec le jeu de données Genomic Benchmarks (human_nontata_promoters).

## Méthodes
- Fréquences de k-mers (k=4) + régression logistique
- Fréquences de k-mers (k=4) + random forest
- CNN 1D (PyTorch) sur séquences encodées en one-hot

## Résultats (jeu de test)
| Modèle | Accuracy | AUC |
|---|---|---|
| Régression logistique | 0.826 | 0.899 |
| CNN (10 époques) | 0.883 | 0.950 |
| Random forest | 0.890 | 0.982 |

Figures : voir le dossier `figures/`.

## Limites
- CNN entraîné peu d'époques, sans réglage d'hyperparamètres.
- Un seul jeu de données, une seule séparation train/test.

## Reproduire
```
pip install genomic-benchmarks scikit-learn pandas numpy matplotlib torch
python 01_load_data.py
python 02_baseline_kmers.py
python 03_compare_models.py
python 04_cnn.py
```