"""
evaluate.py
-----------
Métriques d'évaluation + fonctions de test pour GatedFusionModel.

Spécificités :
  - Support d'un sous-ensemble de classes pour l'évaluation
    (`restrict_labels`) : utile quand dataset/test ne contient qu'un
    sous-ensemble des classes vues à l'entraînement (ex : AD vs PlantDoc).
  - Les prédictions sont masquées (logits = -inf) sur les classes
    non autorisées avant l'argmax : le modèle ne peut pas "sortir" du
    sous-ensemble évalué.
  - Met en avant MACRO-F1 et BALANCED ACCURACY (dataset déséquilibré).

Deux modes de test :
  - test_model              : image + contexte (normal)
  - test_model_images_only  : image seule (contexte neutralisé)

Usage CLI :
    python evaluate.py --checkpoint checkpoints/xxx/best_model.pt
    python evaluate.py --checkpoint checkpoints/xxx/best_model.pt --images-only
"""
import argparse
import json
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)

from model import build_model

# =====================================================================
# 1) Poids de classes
# =====================================================================
def compute_class_weights(train_df, label2idx, device="cpu"):
    """Calcule les poids 'balanced' pour CrossEntropyLoss."""
    counts = train_df["label"].map(label2idx).value_counts().sort_index()
    n_classes = len(counts)
    n_total = counts.sum()
    weights = n_total / (n_classes * counts.values.astype(np.float64))
    return torch.tensor(weights, dtype=torch.float32, device=device)

# =====================================================================
# 2) Sérialisation des métriques
# =====================================================================
def metrics_to_json(metrics):
    """Convertit un dict de métriques evaluate() en JSON-sérialisable."""
    return {
        "loss": metrics["loss"],
        "accuracy": metrics["accuracy"],
        "balanced_acc": metrics["balanced_acc"],
        "macro_f1": metrics["macro_f1"],
        "weighted_f1": metrics["weighted_f1"],
        "precision_per_class": metrics["precision_per_class"],
        "recall_per_class": metrics["recall_per_class"],
        "f1_per_class": metrics["f1_per_class"],
        "support_per_class": metrics["support_per_class"],
        "confusion": metrics["confusion"].tolist(),
        "classification_report": metrics["classification_report"],
    }

# =====================================================================
# 3) Évaluation
# =====================================================================
@torch.no_grad()
def evaluate(
    model,
    loader,
    device,
    criterion: Optional[nn.Module] = None,
    idx2label: Optional[dict] = None,
    restrict_labels: Optional[Sequence[int]] = None,
    use_context: bool = True,
):
    """Évalue le modèle et renvoie un dict de métriques.
        Args:
        restrict_labels : indices autorisés pour l'argmax (masque -inf sinon).
        use_context : si False, appelle model(img) (images seules).
    """
    model.eval()
    all_logits, all_labels = [], []
    total_loss, n_seen = 0.0, 0

    for img, ctx, y in loader:
        img, y = img.to(device), y.to(device)
        if use_context:
            logits = model(img, ctx.to(device))
        else:
            logits = model(img)               # ctx=None → image seule
        
        if criterion is not None:
            total_loss += criterion(logits, y).item() * img.size(0)
        n_seen += img.size(0)
        all_logits.append(logits.detach().cpu())
        all_labels.append(y.detach().cpu())

    logits_full = torch.cat(all_logits)              # [N, C_total]
    y_true      = torch.cat(all_labels).numpy()      # labels complets

    # Masque : les classes non autorisées sont neutralisées
    if restrict_labels is not None:
        eval_labels = list(restrict_labels)
        mask = torch.full((logits_full.size(1),), float("-inf"))
        mask[eval_labels] = 0.0
        logits_used = logits_full + mask
    else:
        # Toutes les classes présentes dans y_true + y_pred
        logits_used = logits_full
        eval_labels = sorted(set(np.unique(y_true).tolist()) |
                             set(logits_used.argmax(dim=1).numpy().tolist()))

    y_pred = logits_used.argmax(dim=1).numpy()

    # Rapport lisible : noms alignés sur les indices évalués
    if idx2label is not None:
        target_names = [idx2label.get(i, f"class_{i}") for i in eval_labels]
    else:
        target_names = None

    cls_report_str = classification_report(
        y_true, y_pred,
        labels=eval_labels,
        target_names=target_names,
        digits=4, zero_division=0,
    )

    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, labels=eval_labels, average=None, zero_division=0,
    )

    return {
        "loss": (total_loss / n_seen) if criterion is not None else None,
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_acc": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "classification_report": cls_report_str,
        "precision_per_class": precision.tolist(),
        "recall_per_class": recall.tolist(),
        "f1_per_class": f1.tolist(),
        "support_per_class": support.tolist(),
        "confusion": confusion_matrix(y_true, y_pred, labels=eval_labels),
        "eval_labels": eval_labels,          # ← nouveau
        "y_true": y_true,
        "y_pred": y_pred,
    }


# =====================================================================
# 4) Affichages
# =====================================================================
def format_metrics(metrics, prefix=""):
    loss_str = f"{metrics['loss']:.4f}" if metrics["loss"] is not None else "n/a"
    return (
        f"{prefix}Loss {loss_str} | "
        f"Acc {metrics['accuracy']:.4f} | "
        f"BalAcc {metrics['balanced_acc']:.4f} | "
        f"Macro-F1 {metrics['macro_f1']:.4f} | "
        f"Weighted-F1 {metrics['weighted_f1']:.4f}"
    )


def print_classification_report(metrics):
    print("\n=== Classification report ===")
    print(metrics["classification_report"])


def print_per_class_report(metrics, idx2label):
    """Affiche P/R/F1/support pour les classes effectivement évaluées."""
    eval_labels = metrics.get("eval_labels") or sorted(idx2label.keys())

    print("\n=== Rapport par classe (compact) ===")
    print(f"{'Classe':<30} {'Prec':>6} {'Recall':>6} {'F1':>6} {'Support':>8}")
    print("-" * 62)
    for i, label_idx in enumerate(eval_labels):
        label = idx2label.get(label_idx, f"class_{label_idx}")
        print(
            f"{label[:29]:<30} "
            f"{metrics['precision_per_class'][i]:>6.3f} "
            f"{metrics['recall_per_class'][i]:>6.3f} "
            f"{metrics['f1_per_class'][i]:>6.3f} "
            f"{metrics['support_per_class'][i]:>8d}"
        )
    print("-" * 62)


def plot_confusion_matrix(metrics, idx2label, save_path=None, normalize=True):
    """Matrice de confusion restreinte aux classes évaluées."""
    import matplotlib.pyplot as plt

    cm = metrics["confusion"].astype(float)
    if normalize:
        row_sums = cm.sum(axis=1, keepdims=True)
        row_sums[row_sums == 0] = 1.0
        cm = cm / row_sums

    eval_labels = metrics.get("eval_labels") or sorted(idx2label.keys())
    labels = [idx2label.get(i, f"class_{i}") for i in eval_labels]

    fig, ax = plt.subplots(figsize=(max(6, len(labels)), max(5, len(labels) - 1)))
    im = ax.imshow(cm, cmap="Blues", vmin=0, vmax=1 if normalize else None)
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_yticklabels(labels)
    ax.set_xlabel("Prédit")
    ax.set_ylabel("Vrai")
    ax.set_title("Matrice de confusion" + (" (normalisée)" if normalize else ""))

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, f"{cm[i, j]:.2f}",
                    ha="center", va="center",
                    color="white" if cm[i, j] > 0.5 else "black",
                    fontsize=9)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"✓ Matrice de confusion sauvegardée : {save_path}")
    else:
        plt.show()
    plt.close(fig)


# =====================================================================
# 5) Test : évaluation finale avec le meilleur checkpoint
# =====================================================================
def _load_checkpoint(checkpoint_path, device):
    """Charge un checkpoint et reconstruit le modèle + métadonnées."""
    ckpt = torch.load(checkpoint_path, map_location=device)
    label2idx = ckpt["label2idx"]
    idx2label = {int(k): v for k, v in ckpt["idx2label"].items()}
    ctx_dim = len(ckpt["ctx_mean"])
    num_classes = len(label2idx)
    # Récupérer le type de modèle 
    model_type = ckpt.get("model_type", "multimodal")
    model = build_model(num_classes=num_classes, ctx_dim=ctx_dim, device=device, model_type=model_type)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, label2idx, idx2label, ckpt


def _discover_present_labels(loader):
    """Parcourt le loader pour lister les classes présentes dans le test."""
    seen = set()
    for _, _, y in loader:
        seen.update(y.tolist())
    return sorted(seen)


def _run_test(checkpoint_path, test_loader, device, out_dir=None,
              use_context=True, plot=True, suffix=""):
    """Fonction interne commune aux deux modes de test."""
    model, label2idx, idx2label, _ckpt = _load_checkpoint(checkpoint_path, device)

    restrict_labels = _discover_present_labels(test_loader)
    idx2label_eval = {i: idx2label.get(i, f"class_{i}") for i in restrict_labels}

    criterion = nn.CrossEntropyLoss()  # non pondéré pour le test

    mode_str = "IMAGES + CONTEXTE" if use_context else "IMAGES SEULES"
    print(f"\n=== Évaluation finale ({mode_str}) ===")
    print(f"Checkpoint       : {checkpoint_path}")
    print(f"Classes évaluées : {list(idx2label_eval.values())}\n")

    metrics = evaluate(
        model, test_loader, device,
        criterion=criterion,
        idx2label=idx2label_eval,
        restrict_labels=restrict_labels,
        use_context=use_context,
    )

    print(format_metrics(metrics, prefix="[test] "))
    print_classification_report(metrics)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        # LE SUFFIXE EST MAINTENANT PASSÉ EN PARAMÈTRE
        

        with open(out_dir / f"test_metrics{suffix}.json", "w") as f:
            json.dump({
                "checkpoint": str(checkpoint_path),
                "use_context": use_context,
                "eval_labels": metrics["eval_labels"],
                "metrics": metrics_to_json(metrics),
                "idx2label_eval": {str(k): v for k, v in idx2label_eval.items()},
                "idx2label_train": {str(k): v for k, v in idx2label.items()},
            }, f, indent=2)

        with open(out_dir / f"classification_report{suffix}.txt", "w") as f:
            f.write(metrics["classification_report"])

        if plot:
            try:
                plot_confusion_matrix(
                    metrics, idx2label_eval,
                    save_path=str(out_dir / f"confusion_matrix{suffix}.png"),
                )
            except Exception as e:
                print(f"⚠️  Matrice de confusion non générée : {e}")

        print(f"\n✓ Résultats sauvegardés dans {out_dir}")

    return metrics


def test_model(checkpoint_path, test_loader, device, out_dir=None, plot=True):
    """Test complet (image + contexte)."""
    return _run_test(checkpoint_path, test_loader, device,
                     out_dir=out_dir, use_context=True, plot=plot,suffix="")


def test_model_images_only(checkpoint_path, test_loader, device,
                           out_dir=None, plot=True):
    """Test avec images seules (le contexte est neutralisé).

    Utile pour mesurer la robustesse du modèle quand les variables
    agro-écologiques ne sont pas disponibles à l'inférence.
    """
    return _run_test(checkpoint_path, test_loader, device,
                     out_dir=out_dir, use_context=False, plot=plot,suffix="_images_only")

def test_baseline(checkpoint_path, test_loader, device,
                  out_dir=None, plot=True):
    """Test de la vraie baseline (ResNet18 seul, sans branche contextuelle)."""
    # use_context=False est passé par sécurité, mais ImageOnlyModel l'ignore de toute façon
    return _run_test(checkpoint_path, test_loader, device,
                     out_dir=out_dir, use_context=False, plot=plot, 
                     suffix="_baseline")

# =====================================================================
# 6) CLI
# =====================================================================
def main():
    parser = argparse.ArgumentParser(description="Évaluation du modèle sur le test.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images-only", action="store_true",
                        help="Évalue le modèle avec uniquement les images (sans contexte)")
    parser.add_argument("--out-dir", default=None,
                        help="dossier de sauvegarde (défaut : à côté du checkpoint)")
    parser.add_argument("--noise", type=float, default=None,
                        help="niveau de bruit du contexte (défaut : celui du checkpoint)")
    parser.add_argument("--no-plot", action="store_true",
                        help="ne pas générer la matrice de confusion")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device : {device}")

    ckpt = torch.load(args.checkpoint, map_location=device)
    noise = args.noise if args.noise is not None else ckpt.get("noise_level", 2.0)
    # Détection du type de modèle
    model_type = ckpt.get("model_type", "multimodal")
    print(f"Type de modèle détecté : {model_type}")

    from prepare_data2 import get_dataloaders, BATCH_SIZE, NUM_WORKERS
    data = get_dataloaders(noise_level=noise, batch_size=BATCH_SIZE)
    test_loader = data["test_loader"]

    out_dir = Path(args.out_dir) if args.out_dir else Path(args.checkpoint).parent

    # Routage automatique vers la bonne fonction
    if model_type == "image_only":
        if args.images_only:
            print("⚠️  Le flag --images-only est ignoré pour la baseline (elle est déjà sans contexte).")
        fn = test_baseline
    else:
        if args.images_only:
            fn = test_model_images_only
        else:
            fn = test_model

    fn(args.checkpoint, test_loader, device,
       out_dir=out_dir, plot=not args.no_plot)


if __name__ == "__main__":
    main()
