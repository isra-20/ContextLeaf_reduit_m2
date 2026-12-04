
# ContextLeaf‑Réduit : Diagnostic multimodal de maladies des plantes

> **Implémentation allégée du framework ContextLeafXAI**
> *Inspiré de l'article : “Context aware multimodal plant disease diagnosis using agro ecological metadata and explainable inference”* (Nagur Zakeeya & Swarna Latha Sugali)

Ce dépôt propose une version simplifiée et reproductible de **ContextLeafXAI**, un cadre multimodal qui combine des **images de feuilles** et des **métadonnées agro‑écologiques** (température, humidité, pluviométrie, pH du sol, carbone organique) pour diagnostiquer les maladies des plantes.
Le modèle implémenté est une **Gated Fusion Model** : un ResNet‑18 pour l’image, un MLP pour le contexte, et une porte (gate) qui apprend à pondérer dynamiquement chaque modalité.

---

## 🏗️ Architecture du modèle

L’article original propose **LeafContextReasonNet**, une architecture à fusion guidée par la fiabilité des données. Notre implémentation en est une version réduite mais fonctionnelle.

![Architecture du modèle Gated Fusion](docs/gated_fusion_multimodal_architecture.png)

| Composant | Rôle | Détail dans ce dépôt |
|-----------|------|----------------------|
| **Encodeur visuel** | Extraire les symptômes à partir de l’image | ResNet‑18 pré‑entraîné sur ImageNet, sans la couche `fc` → vecteur de 512 dimensions |
| **Encodeur contextuel** | Encoder les 5 variables agro‑écologiques | MLP : 5 → 64 → 32 (ReLU + Dropout) |
| **Mécanisme de porte (gate)** | Décider du poids relatif image/contexte | Petite couche linéaire (544 → 1) + Sigmoïde → \( g \in [0,1] \) |
| **Fusion** | Combiner les deux modalités | Concaténation pondérée : \( [g \cdot v,\; (1-g) \cdot c] \) |
| **Classifieur** | Prédire la maladie | Couche linéaire (544 → `num_classes`) |

**Porte (gate)** :
C'est le cœur de la gated fusion. Elle prend la concaténation des deux embeddings ([v, c]) et produit un scalaire g via une sigmoïde. g pondère l'image, (1-g) pondère le contexte. L'intuition est que le réseau apprend à faire confiance à la modalité la plus informative pour chaque échantillon, comme dans la reliability-aware gated fusion de ContextLeafXAI.

**Différences avec l’article original** :

- L’article utilise EfficientNet‑B3 + ViT‑B/16 pour l’image ; nous utilisons un ResNet‑18 plus léger.
- L’article gère des métadonnées plus riches (météo, sol, géographie, saison, qualité des données) ; nous nous limitons à 5 features synthétiques corrélées au label.
- L’article propose une double explication (Grad‑CAM + attribution contextuelle) ; notre version se concentre sur la classification.

---

## 📂 Datasets utilisés

| Dataset | Contenu | Utilisation dans ce projet |
|---------|---------|----------------------------|
| **PlantDoc‑OD** (Object Detection) | Images de feuilles annotées (format XML) – 8 classes de tomate | **Entraînement** : les images sont copiées dans `dataset/train/<classe>` après mapping via `CLASS_MAP` |
| **PlantDoc‑Dataset** (classification) | Images déjà organisées en dossiers par classe | **Entraînement** : ajoutées aux mêmes classes cibles |
| **AD** | 4 classes : Healthy, Bacterial Spot, Early Blight, Mosaic Virus | **Test** : évaluation finale sur un jeu de données différent (cross‑dataset) |

**Classes cibles (8)** : Healthy, Bacterial Spot, Early Blight, Late Blight, Leaf Mold, Mosaic Virus, Septoria Leaf Spot, Yellow Leaf Curl.

> ⚠️ **Important** : Les jeux de données ne sont **pas** versionnés dans ce dépôt (voir `.gitignore`). Vous devez les télécharger séparément et les placer dans `raw_data/` (ou adapter les chemins dans `prepare_data1.py`).

---

## 📁 Rôle de chaque fichier

| Fichier | Description |
|---------|-------------|
| `prepare_data1.py` | **Préparation des données** : parcourt les dossiers bruts (PlantDoc‑OD, PlantDoc‑Dataset, AD), applique le mapping des classes et copie les images dans `dataset/train/` et `dataset/test/`. |
| `prepare_data2.py` | **Pipeline multimodal** : construit un DataFrame (image, label, split), génère 5 features contextuelles synthétiques corrélées au label, normalise les features (stats du train uniquement), et fournit les `DataLoader` PyTorch. |
| `model.py` | **Définition du modèle** : `GatedFusionModel` (ResNet‑18 + MLP + gate) et  `ImageOnlyModel` fonction Baseline  et fonction `build_model()`. |
| `train.py` | **Boucle d’entraînement** : split stratifié train/validation, early stopping sur le macro‑F1, class weights pour le déséquilibre, sauvegarde du meilleur checkpoint et évaluation finale sur le test. |
| `evaluate.py` | **Métriques** : calcul des poids de classes, évaluation (`evaluate`) avec support d’un sous‑ensemble de classes (`restrict_labels`), rapport de classification, matrice de confusion. |
| `contextLeaf_reduit.ipynb` | **Notebook d’exécution** : enchaîne les étapes (préparation, entraînement, évaluation) de façon interactive. |

---
## 📊 Résultats

Les résultats ci-dessous correspondent aux expériences sauvegardées dans `checkpoints/`. 
Le modèle a été entraîné sur les 8 classes de PlantDoc et évalué en cross-dataset sur les 4 classes du jeu AD.

### ⚙️ Configuration des expériences
*   **Époques maximum** : 20
*   **Learning Rate** : 1e-4
*   **Weight Decay** : 1e-4
*   **Bruit contextuel (noise_level)** : 1.5
*   **Batch Size** : 32

---

### 🟢 Cas 1 : Modèle Multimodal (Image + Contexte)
*Fichiers de référence : `args1.json`, `best_val_metrics1.json`, `test_metrics1.json`, `classifiction_report1.txt`*
*   **Meilleure époque (Early Stopping)** : 8

**Performances globales :**

| Métrique | Validation (PlantDoc) | Test (AD) |
| :--- | :--- | :--- |
| **Accuracy** | 0.6403| 0.7072 |
| **Balanced Accuracy** | 0.6445 | 0.5075 |
| **Macro-F1** | 0.6548 | 0.5362 |
| **Weighted-F1** | 0.6397 | 0.6667 |

**Rapport de classification détaillé (Test AD) :**

| Classes | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Bacterial Spot | 0.7636 | 0.4375 | 0.5563 | 96 |
| Early Blight | 0.4000 | 0.3636 | 0.3810 | 11 |
| Healthy | 0.8438 | 0.2596 | 0.3971 | 104 |
| Mosaic Virus | 0.6963 | 0.9691 | 0.8103 | 291 |
| **Accuracy** | | | **0.7072** | **502** |
| **Macro avg** | 0.6759 | 0.5075 | 0.5362 | 502 |
| **Weighted avg** | 0.7332 | 0.7072 | 0.6667 | 502 |

---

### 🔵 Cas 2 : Modèle Images Only (Gated Fusion évalué sans contexte)
*Fichiers de référence : `test_metrics_images_only.json`, `classification_report_images_only.txt`*
*Note : Évalué sur le même checkpoint que le Cas 1, mais avec `use_context: false`.*

**Performances globales :**

| Métrique | Test (AD) |
| :--- | :--- |
| **Accuracy** | 0.7072 |
| **Balanced Accuracy** | 0.5075 |
| **Macro-F1** | 0.5362 |
| **Weighted-F1** | 0.6667 |

**Rapport de classification détaillé (Test AD) :**

| Classes | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Bacterial Spot | 0.7636 | 0.4375 | 0.5563 | 96 |
| Early Blight | 0.4000 | 0.3636 | 0.3810 | 11 |
| Healthy | 0.8438 | 0.2596 | 0.3971 | 104 |
| Mosaic Virus | 0.6963 | 0.9691 | 0.8103 | 291 |
| **Accuracy** | | | **0.7072** | **502** |
| **Macro avg** | 0.6759 | 0.5075 | 0.5362 | 502 |
| **Weighted avg** | 0.7332 | 0.7072 | 0.6667 | 502 |

---

### 🟡 Cas 3 : Baseline (ResNet-18 Image Only)
*Fichiers de référence : `args_baseline.json`, `best_val_metrics_baseline.json`, `test_metrics_baseline.json`, `classification_report_baseline.txt`*
*   **Meilleure époque (Early Stopping)** : 7

**Performances globales :**

| Métrique | Validation (PlantDoc) | Test (AD) |
| :--- | :--- | :--- |
| **Accuracy** |  0.6491  | 0.7052 |
| **Balanced Accuracy** |  0.6594| 0.5212 |
| **Macro-F1** |  0.6681| 0.5660 |
| **Weighted-F1** |  0.6473 | 0.6781 |

**Rapport de classification détaillé (Test AD) :**

| Classes | Precision | Recall | F1-score | Support |
| :--- | ---: | ---: | ---: | ---: |
| Bacterial Spot | 0.6230 | 0.3958 | 0.4841 | 96 |
| Early Blight | 0.5714 | 0.3636 | 0.4444 | 11 |
| Healthy | 0.8200 | 0.3942 | 0.5325 | 104 |
| Mosaic Virus | 0.7057 | 0.9313 | 0.8030 | 291 |
| **Accuracy** | | | **0.7052** | **502** |
| **Macro avg** | 0.6800 | 0.5212 | 0.5660 | 502 |
| **Weighted avg** | 0.7106 | 0.7052 | 0.6781 | 502 |

---

### 💡 Résumé comparatif (Test AD)

| Modèle | Accuracy | Balanced Acc | Macro-F1 | Weighted-F1 |
| :--- | :--- | :--- | :--- | :--- |
| **Multimodal (Cas 1)** | **70.72%** | 50.75% | 53.62% | 66.67% |
| **Images Only (Cas 2)** | **70.72%** | 50.75% | 53.62% | 66.67% |
| **Baseline (ResNet18)** | 70.52% | **52.12%** | **56.60%** | **67.81%** |

*À noter : Les performances entre le Cas 1 et le Cas 2 sont strictement identiques. Cela suggère que sur ce jeu de test spécifique (AD), l'ajout du contexte n'a pas modifié les prédictions finales du modèle par rapport à une inférence purement visuelle.*

### 4. Matrice de confusion du Modèle Multimodal (Test AD)

*Cette matrice illustre les performances du modèle sur les 4 classes du jeu de test AD. Les lignes représentent les vraies classes, les colonnes les prédictions.*

![Matrice de confusion](docs/confusion_matrix1.png)

## 📝 Réferences

**Zakeeya, N., & Sugali, S. L. (2026).**  
*Context aware multimodal plant disease diagnosis using agro ecological metadata and explainable inference.*  
**Discover Computing**, 29(734).  
DOI : [10.1007/s10791-026-10536-9](https://doi.org/10.1007/s10791-026-10536-9)
