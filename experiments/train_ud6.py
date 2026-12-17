import csv
import json
import os
import sys
from pathlib import Path
from typing import List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# Resolver raíz del proyecto para importar models.ud6_resnet sin importar el directorio de ejecución
CURRENT_FILE = Path(__file__).resolve()
REPO_ROOT = CURRENT_FILE.parent.parent  
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from backend.models.ud6_resnet import UD6LightResNet  # noqa: E402

CLASS_NAMES = ["mancha_gris", "roya_comun", "sana", "tizon_norteno"]
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def resolve_vision_dir(repo_root: Path) -> Path:
    """Busca data/vision dentro del proyecto o un nivel arriba si está en Equipo5_ProyectoFinal."""
    candidates = [
        repo_root / "data" / "vision",
        repo_root.parent / "data" / "vision",
    ]
    for path in candidates:
        if (path / "train").exists() and (path / "val").exists() and (path / "test").exists():
            return path
    raise FileNotFoundError(
        f"No se encontró data/vision con train, val y test en: {[str(c) for c in candidates]}"
    )


def get_transforms() -> Tuple[transforms.Compose, transforms.Compose]:
    train_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomVerticalFlip(p=0.3),
        transforms.RandomRotation(degrees=20),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.03),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    eval_tf = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return train_tf, eval_tf


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer=None,
) -> Tuple[float, float]:
    is_train = optimizer is not None
    model.train() if is_train else model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            if is_train:
                optimizer.zero_grad(set_to_none=True)

            outputs = model(images)
            loss = criterion(outputs, labels)

            if is_train:
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * images.size(0)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    return total_loss / max(total, 1), correct / max(total, 1)


def plot_curves(history: List[dict], out_path: Path) -> None:
    epochs = [row["epoch"] for row in history]
    train_loss = [row["train_loss"] for row in history]
    val_loss = [row["val_loss"] for row in history]
    train_acc = [row["train_acc"] for row in history]
    val_acc = [row["val_acc"] for row in history]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

    ax1.plot(epochs, train_loss, label="Train Loss", marker="o", markersize=3)
    ax1.plot(epochs, val_loss, label="Val Loss", marker="o", markersize=3)
    ax1.set_title("Curva de Pérdida (Loss)")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("CrossEntropyLoss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, train_acc, label="Train Acc", marker="o", markersize=3)
    ax2.plot(epochs, val_acc, label="Val Acc", marker="o", markersize=3)
    ax2.set_title("Curva de Exactitud (Accuracy)")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def compute_and_plot_confusion_matrix(
    model: nn.Module,
    loader: DataLoader,
    class_names: List[str],
    device: torch.device,
    out_path: Path,
) -> Tuple[np.ndarray, float]:
    model.eval()
    all_preds: List[int] = []
    all_labels: List[int] = []

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds.tolist())
            all_labels.extend(labels.numpy().tolist())

    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    test_acc = float((y_true == y_pred).mean()) if len(y_true) > 0 else 0.0

    num_c = len(class_names)
    cm = np.zeros((num_c, num_c), dtype=np.int64)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.colorbar(im, ax=ax)

    ax.set_xticks(np.arange(num_c))
    ax.set_yticks(np.arange(num_c))
    ax.set_xticklabels(class_names, rotation=25, ha="right")
    ax.set_yticklabels(class_names)
    ax.set_xlabel("Predicción")
    ax.set_ylabel("Etiqueta real")
    ax.set_title(f"Matriz de Confusión en Test (Acc: {test_acc:.4f})")

    thresh = cm.max() / 2.0 if cm.max() > 0 else 0.0
    for i in range(num_c):
        for j in range(num_c):
            ax.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    return cm, test_acc


class GradCAM:
    """Grad-CAM estándar sobre un módulo objetivo de PyTorch."""

    def __init__(self, model: UD6LightResNet, target_layer: nn.Module):
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._fwd_handle = target_layer.register_forward_hook(self._save_activation)
        self._bwd_handle = target_layer.register_full_backward_hook(self._save_gradient)

    def _save_activation(self, module, inp, out):
        self.activations = out.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        self.gradients = grad_output[0].detach()

    def generate(self, input_tensor: torch.Tensor, class_idx: int) -> np.ndarray:
        self.model.eval()
        self.model.zero_grad(set_to_none=True)

        logits = self.model(input_tensor)
        score = logits[:, class_idx]
        score.backward()

        # Pesos por promedio global de gradientes (GAP)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = torch.relu(cam)
        cam = torch.nn.functional.interpolate(
            cam, size=(IMG_SIZE, IMG_SIZE), mode="bilinear", align_corners=False
        )
        cam_np = cam.squeeze().cpu().numpy()
        if cam_np.max() > cam_np.min():
            cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
        else:
            cam_np = np.zeros_like(cam_np)
        return cam_np

    def remove_hooks(self):
        self._fwd_handle.remove()
        self._bwd_handle.remove()


def select_dark_bg_roya_samples(test_dataset: datasets.ImageFolder, max_samples: int = 4) -> List[Path]:
    """Selecciona imágenes de roya_comun priorizando las que tienen fondo oscuro/negro."""
    roya_idx = test_dataset.class_to_idx.get("roya_comun", 1)
    scored_paths: List[Tuple[float, Path]] = []

    for img_path, label in test_dataset.samples:
        if label != roya_idx:
            continue
        with Image.open(img_path).convert("RGB") as im:
            arr = np.asarray(im.resize((IMG_SIZE, IMG_SIZE)), dtype=np.float32) / 255.0
            # Brillo promedio de bordes de la imagen como proxy de fondo negro/oscuro
            border_mask = np.ones((IMG_SIZE, IMG_SIZE), dtype=bool)
            border_mask[24:-24, 24:-24] = False
            border_brightness = float(arr[border_mask].mean())
            scored_paths.append((border_brightness, Path(img_path)))

    # Menor brillo en los bordes => fondo más oscuro/negro
    scored_paths.sort(key=lambda item: item[0])
    return [p for _, p in scored_paths[:max_samples]]


def save_gradcam_roya_grid(
    model: UD6LightResNet,
    test_dataset: datasets.ImageFolder,
    eval_tf: transforms.Compose,
    device: torch.device,
    out_path: Path,
) -> None:
    sample_paths = select_dark_bg_roya_samples(test_dataset, max_samples=4)
    if not sample_paths:
        print("Aviso: no se encontraron imágenes de roya_comun en test para Grad-CAM.")
        return

    roya_idx = test_dataset.class_to_idx.get("roya_comun", 1)
    gradcam = GradCAM(model, model.target_layer)

    n = len(sample_paths)
    fig, axes = plt.subplots(n, 2, figsize=(8, 3.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row_idx, img_path in enumerate(sample_paths):
        with Image.open(img_path).convert("RGB") as pil_img:
            resized_pil = pil_img.resize((IMG_SIZE, IMG_SIZE))
            orig_np = np.asarray(resized_pil, dtype=np.float32) / 255.0

        tensor_img = eval_tf(pil_img).unsqueeze(0).to(device)
        with torch.no_grad():
            pred_probs = torch.softmax(model(tensor_img), dim=1).squeeze(0).cpu().numpy()
        pred_idx = int(pred_probs.argmax())
        pred_name = test_dataset.classes[pred_idx]

        # Generamos Grad-CAM hacia roya_comun para inspeccionar si atiende lesiones en la hoja
        heatmap = gradcam.generate(tensor_img, class_idx=roya_idx)
        colored_cam = plt.cm.jet(heatmap)[:, :, :3]
        overlay = np.clip(0.55 * orig_np + 0.45 * colored_cam, 0.0, 1.0)

        axes[row_idx, 0].imshow(orig_np)
        axes[row_idx, 0].set_title(f"{img_path.name} | Pred: {pred_name} ({pred_probs[pred_idx]:.2f})")
        axes[row_idx, 0].axis("off")

        axes[row_idx, 1].imshow(overlay)
        axes[row_idx, 1].set_title("Grad-CAM (roya_comun: hoja vs. fondo)")
        axes[row_idx, 1].axis("off")

    gradcam.remove_hooks()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


# Calculo de F1-Score
def compute_classification_metrics(cm: np.ndarray, class_names: List[str]) -> dict:
    
    tp = np.diag(cm).astype(np.float64)
    fp = cm.sum(axis=0).astype(np.float64) - tp
    fn = cm.sum(axis=1).astype(np.float64) - tp
    support = cm.sum(axis=1).astype(np.float64)

    precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
    recall = np.divide(tp, tp + fn, out=np.zeros_like(tp), where=(tp + fn) > 0)
    denom = precision + recall
    f1 = np.divide(2 * precision * recall, denom, out=np.zeros_like(denom), where=denom > 0)

    per_class = {}
    for idx, name in enumerate(class_names):
        per_class[name] = {
            "precision": round(float(precision[idx]), 6),
            "recall": round(float(recall[idx]), 6),
            "f1_score": round(float(f1[idx]), 6),
            "support": int(support[idx]),
        }

    total_support = max(float(support.sum()), 1.0)
    macro_f1 = float(f1.mean()) if len(f1) > 0 else 0.0
    weighted_f1 = float((f1 * support).sum() / total_support)

    return {
        "per_class": per_class,
        "macro_f1": round(macro_f1, 6),
        "weighted_f1": round(weighted_f1, 6),
    }

def main(epochs: int = 25, batch_size: int = 32, lr: float = 1e-3, seed: int = 42) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vision_dir = resolve_vision_dir(REPO_ROOT)

    train_tf, eval_tf = get_transforms()
    train_ds = datasets.ImageFolder(vision_dir / "train", transform=train_tf)
    val_ds = datasets.ImageFolder(vision_dir / "val", transform=eval_tf)
    test_ds = datasets.ImageFolder(vision_dir / "test", transform=eval_tf)

    pin_mem = device.type == "cuda"
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=pin_mem)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_mem)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=2, pin_memory=pin_mem)

    model = UD6LightResNet(num_classes=len(train_ds.classes), dropout_rate=0.2).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    checkpoints_dir = REPO_ROOT / "models" / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoints_dir / "ud6_cnn.pt"

    outputs_dir = CURRENT_FILE.parent / "outputs_ud6"
    outputs_dir.mkdir(parents=True, exist_ok=True)

    best_val_acc = -1.0
    best_epoch = 0
    history: List[dict] = []

    print(f"Entrenando UD6LightResNet desde cero en {device} | Dataset: {vision_dir}")
    for epoch in range(1, epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer=optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)
        scheduler.step()

        row = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_acc": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_acc": round(val_acc, 6),
        }
        history.append(row)
        print(
            f"Época [{epoch:02d}/{epochs:02d}] "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            torch.save(
                {
                    "model_name": "ud6_cnn",
                    "architecture": "UD6LightResNet",
                    "epoch": best_epoch,
                    "val_acc": best_val_acc,
                    "classes": train_ds.classes,
                    "img_size": IMG_SIZE,
                    "model_state_dict": model.state_dict(),
                },
                checkpoint_path,
            )

    # Cargar el mejor checkpoint para evaluación final en test y Grad-CAM
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])

    test_loss, _ = run_epoch(model, test_loader, criterion, device, optimizer=None)
    cm, test_acc = compute_and_plot_confusion_matrix(
        model, test_loader, test_ds.classes, device, outputs_dir / "matriz_confusion_test.png"
    )
    cls_metrics = compute_classification_metrics(cm, test_ds.classes)
    plot_curves(history, outputs_dir / "curvas_entrenamiento.png")
    save_gradcam_roya_grid(model, test_ds, eval_tf, device, outputs_dir / "gradcam_roya_fondo_negro.png")

    with open(outputs_dir / "history_ud6.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "train_acc", "val_loss", "val_acc"])
        writer.writeheader()
        writer.writerows(history)

    summary = {
       "checkpoint": str(checkpoint_path),
        "best_epoch": best_epoch,
        "best_val_acc": round(best_val_acc, 6),
        "test_loss": round(test_loss, 6),
        "test_acc": round(test_acc, 6),
        "macro_f1": cls_metrics["macro_f1"],
        "weighted_f1": cls_metrics["weighted_f1"],
        "per_class_metrics": cls_metrics["per_class"],
        "classes": test_ds.classes,
        "confusion_matrix": cm.tolist(),
    }
    with open(outputs_dir / "metrics_ud6.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)

    print(f"Checkpoint guardado en: {checkpoint_path}")
    print(f"Resultados y gráficos guardados en: {outputs_dir}")



if __name__ == "__main__":
    main(epochs=20, batch_size=32, lr=1e-3)
   