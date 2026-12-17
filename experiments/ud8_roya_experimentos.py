"""UD8: evalua metodos para detectar roya_comun sin el atajo del fondo negro (SEED = 42)."""
import csv
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from sklearn.metrics import roc_auc_score
from torchvision.models import ResNet18_Weights, resnet18

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "experiments"))

from backend.models.lora import BACKBONE  # noqa: E402
from backend.models.vae import VAEConv, bloque_bajada, bloque_subida, perdida_vae  # noqa: E402
from ud8_entrenar_vae import CLASES, errores_por_lote, fijar_semilla  # noqa: E402

SEED = 42
DATOS = ROOT / "data" / "vision_sin_fondo_negro"
CONOCIDAS = ["mancha_gris", "sana", "tizon_norteno"]
SALIDA_CSV = ROOT / "experiments" / "ud8_roya_resultados.csv"


def cargar_dir(base, split, clases, tam=128):
    fotos, etiquetas = [], []
    for c in clases:
        for r in sorted((base / split / c).iterdir()):
            im = Image.open(r).convert("RGB").resize((tam, tam), Image.Resampling.BILINEAR)
            fotos.append(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1))
            etiquetas.append(c)
    return torch.stack(fotos), np.array(etiquetas)


def mascara_natural_test(inedita="roya_comun"):
    """True en fotos de test que ya tenian fondo natural en data/vision."""
    natural = []
    for r in sorted((ROOT / "data" / "vision" / "test" / inedita).iterdir()):
        f = np.asarray(Image.open(r).convert("RGB"))
        esq = np.concatenate([f[:8, :8].ravel(), f[:8, -8:].ravel(), f[-8:, :8].ravel(), f[-8:, -8:].ravel()])
        natural.append((esq < 15).mean() <= 0.5)
    return np.array(natural, dtype=bool)


def mascara_hoja(x):
    bordes = torch.cat([x[:, :, :3, :].flatten(2), x[:, :, -3:, :].flatten(2),
                        x[:, :, :, :3].flatten(2), x[:, :, :, -3:].flatten(2)], dim=2)
    fondo = bordes.median(dim=2).values[:, :, None, None]
    hoja = ((x - fondo).abs().mean(dim=1) > 0.08).float()
    h, w = x.shape[2], x.shape[3]
    centro = torch.zeros_like(hoja)
    centro[:, h // 4:3 * h // 4, w // 4:3 * w // 4] = 1.0
    return torch.where((hoja.sum((1, 2)) < 20)[:, None, None], centro, hoja)


@torch.no_grad()
def puntuar_reconstruccion(modelo, fotos, dispositivo, modo="mse", lote=64):
    modelo.eval()
    puntajes = []
    for i in range(0, len(fotos), lote):
        x = fotos[i:i + lote].to(dispositivo).float() / 255.0
        rec, _, _ = modelo(x)
        mapa = ((rec - x) ** 2).mean(dim=1)
        if modo == "mse":
            puntajes.append(mapa.mean((1, 2)).cpu())
            continue
        hoja = mascara_hoja(x)
        if modo in ("p95", "p99"):
            q = 0.95 if modo == "p95" else 0.99
            vals = [torch.quantile(mapa[j][hoja[j] > 0.5], q) for j in range(len(x))]
            puntajes.append(torch.stack(vals).cpu())
        else:
            k = 16 if modo == "parche16" else 32
            suma = F.avg_pool2d((mapa * hoja)[:, None], k, stride=4)
            frac = F.avg_pool2d(hoja[:, None], k, stride=4)
            valido = frac >= 0.5
            parches = suma / frac.clamp(min=1e-6)
            scores = [parches[j][valido[j] if valido[j].any() else torch.ones_like(valido[j])].max()
                      for j in range(len(x))]
            puntajes.append(torch.stack(scores).cpu())
    return torch.cat(puntajes).numpy()


def ajustar_mahalanobis(z_train, y_train):
    clases = sorted(set(y_train))
    medias = {c: z_train[y_train == c].mean(axis=0) for c in clases}
    residuos = np.vstack([z_train[y_train == c] - medias[c] for c in clases])
    cov = np.cov(residuos, rowvar=False) + 1e-3 * np.eye(z_train.shape[1])
    return medias, np.linalg.inv(cov)


def dist_mahalanobis(z, medias, inv_cov):
    dists = [((z - mu) @ inv_cov * (z - mu)).sum(axis=1) for mu in medias.values()]
    return np.min(np.stack(dists, axis=1), axis=1)


def dist_knn(z_train, z_eval, k=5):
    mu, std = z_train.mean(0), z_train.std(0).clip(min=1e-6)
    zt = torch.tensor((z_train - mu) / std, dtype=torch.float32)
    ze = torch.tensor((z_eval - mu) / std, dtype=torch.float32)
    return torch.cdist(ze, zt).topk(k, largest=False).values.mean(dim=1).numpy()


class VAE256(nn.Module):
    def __init__(self, latente=128):
        super().__init__()
        self.codificador = nn.Sequential(
            bloque_bajada(3, 32), bloque_bajada(32, 64), bloque_bajada(64, 128),
            bloque_bajada(128, 256), bloque_bajada(256, 256), bloque_bajada(256, 256), nn.Flatten())
        self.mu = nn.Linear(256 * 4 * 4, latente)
        self.logvar = nn.Linear(256 * 4 * 4, latente)
        self.entrada_decodificador = nn.Linear(latente, 256 * 4 * 4)
        self.decodificador = nn.Sequential(
            bloque_subida(256, 256), bloque_subida(256, 256), bloque_subida(256, 128),
            bloque_subida(128, 64), bloque_subida(64, 32),
            nn.ConvTranspose2d(32, 3, 4, stride=2, padding=1), nn.Sigmoid())

    def forward(self, x):
        h = self.codificador(x)
        mu, logvar = self.mu(h), self.logvar(h)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu) if self.training else mu
        return self.decodificador(self.entrada_decodificador(z).view(-1, 256, 4, 4)), mu, logvar


class ExtractorPerceptual(nn.Module):
    def __init__(self):
        super().__init__()
        red = resnet18(weights=ResNet18_Weights.DEFAULT)
        self.capas = nn.Sequential(red.conv1, red.bn1, red.relu, red.maxpool, red.layer1, red.layer2).eval()
        for p in self.capas.parameters():
            p.requires_grad = False
        self.register_buffer("m", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("s", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, rec, obj):
        with torch.no_grad():
            f_obj = self.capas((obj - self.m) / self.s)
        return F.l1_loss(self.capas((rec - self.m) / self.s), f_obj) * 200.0


def entrenar_variante(x_train, x_val, dispositivo, latente=128, beta=1.0, tam=128, perceptual=False):
    fijar_semilla(SEED)
    lote = 32 if tam == 256 else 64
    modelo = (VAE256(latente) if tam == 256 else VAEConv(latente)).to(dispositivo)
    opt = torch.optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=40)
    perc = ExtractorPerceptual().to(dispositivo) if perceptual else None
    gen = torch.Generator().manual_seed(SEED)
    mejor, estado = float("inf"), None
    for _ in range(40):
        modelo.train()
        orden = torch.randperm(len(x_train), generator=gen)
        for i in range(0, len(orden), lote):
            limpio = x_train[orden[i:i + lote]].to(dispositivo).float() / 255.0
            voltear = torch.rand(len(limpio), device=dispositivo) < 0.5
            limpio = torch.where(voltear[:, None, None, None], limpio.flip(3), limpio)
            ruidoso = (limpio + 0.05 * torch.randn_like(limpio)).clamp(0, 1)
            rec, mu, logvar = modelo(ruidoso)
            loss, _, _ = perdida_vae(rec, limpio, mu, logvar, beta)
            if perc is not None:
                loss = loss + perc(rec, limpio)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sched.step()
        modelo.eval()
        with torch.no_grad():
            val_loss = 0.0
            for i in range(0, len(x_val), lote):
                vx = x_val[i:i + lote].to(dispositivo).float() / 255.0
                rec, mu, logvar = modelo(vx)
                l, _, _ = perdida_vae(rec, vx, mu, logvar, beta)
                if perc is not None:
                    l = l + perc(rec, vx)
                val_loss += l.item() * len(vx)
            val_loss /= len(x_val)
        if val_loss < mejor:
            mejor = val_loss
            estado = {k: v.cpu() for k, v in modelo.state_dict().items()}
    modelo.load_state_dict({k: v.to(dispositivo) for k, v in estado.items()})
    return modelo


@torch.no_grad()
def embeddings_vit(fotos, dispositivo, lote=64):
    red = timm.create_model(BACKBONE, pretrained=True, num_classes=0).to(dispositivo).eval()
    cfg = red.pretrained_cfg
    m = torch.tensor(cfg.get("mean", (0.5, 0.5, 0.5)), device=dispositivo).view(1, 3, 1, 1)
    s = torch.tensor(cfg.get("std", (0.5, 0.5, 0.5)), device=dispositivo).view(1, 3, 1, 1)
    sal = []
    for i in range(0, len(fotos), lote):
        x = (fotos[i:i + lote].to(dispositivo).float() / 255.0 - m) / s
        sal.append(red(x).cpu())
    return torch.cat(sal).numpy()


def evaluar(filas, bloque, variante, inedita, s_val, s_test, s_in, nat_mask=None):
    umbral = float(np.percentile(s_val, 95))
    auroc = float(roc_auc_score(np.r_[np.zeros(len(s_test)), np.ones(len(s_in))], np.r_[s_test, s_in]))
    det = float((s_in > umbral).mean())
    fa = float((s_test > umbral).mean())
    auroc_nat = ""
    if nat_mask is not None and nat_mask.sum() >= 5:
        s_nat = s_in[nat_mask]
        auroc_nat = round(float(roc_auc_score(np.r_[np.zeros(len(s_test)), np.ones(len(s_nat))], np.r_[s_test, s_nat])), 4)
    fila = {
        "bloque": bloque, "variante": variante, "inedita": inedita,
        "auroc": round(auroc, 4), "deteccion_p95": round(det, 4),
        "falsas_alarmas": round(fa, 4), "auroc_natural": auroc_nat,
        "media_conocidas": round(float(s_test.mean()), 5),
        "media_inedita": round(float(s_in.mean()), 5),
        "umbral_p95": round(umbral, 5),
    }
    filas.append(fila)
    with open(SALIDA_CSV, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    print(f"[{bloque}] {variante} ({inedita}) | AUROC {fila['auroc']} | det {det:.1%} | FA {fa:.1%} | nat {auroc_nat}")


def main():
    t0 = time.time()
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Dispositivo: {dispositivo} | Datos: {DATOS}")
    nat_roya = mascara_natural_test("roya_comun")
    print(f"Roya test total: {len(nat_roya)} | fondo natural original: {nat_roya.sum()}")

    x_tr, y_tr = cargar_dir(DATOS, "train", CONOCIDAS, 128)
    x_va, _ = cargar_dir(DATOS, "val", CONOCIDAS, 128)
    x_te, _ = cargar_dir(DATOS, "test", CONOCIDAS, 128)
    x_in, _ = cargar_dir(DATOS, "test", ["roya_comun"], 128)
    filas = []

    # Bloque 1: puntuacion local sin reentrenar (checkpoint base en solo lectura)
    ckpt = torch.load(ROOT / "models" / "checkpoints" / "ud8_vae.pt", map_location=dispositivo, weights_only=True)
    vae_base = VAEConv(latente=ckpt["latente"]).to(dispositivo)
    vae_base.load_state_dict(ckpt["modelo"])
    for modo, nombre in [("mse", "MSE foto completa"), ("p95", "Hoja p95"), ("p99", "Hoja p99"),
                         ("parche16", "Parche max 16x16"), ("parche32", "Parche max 32x32")]:
        evaluar(filas, "1_puntuacion", nombre, "roya_comun",
                puntuar_reconstruccion(vae_base, x_va, dispositivo, modo),
                puntuar_reconstruccion(vae_base, x_te, dispositivo, modo),
                puntuar_reconstruccion(vae_base, x_in, dispositivo, modo), nat_roya)

    # Bloque 2: distancia en espacio latente del VAE base
    _, z_tr = errores_por_lote(vae_base, x_tr, dispositivo)
    _, z_va = errores_por_lote(vae_base, x_va, dispositivo)
    _, z_te = errores_por_lote(vae_base, x_te, dispositivo)
    _, z_in = errores_por_lote(vae_base, x_in, dispositivo)
    medias, inv_cov = ajustar_mahalanobis(z_tr, y_tr)
    evaluar(filas, "2_latente_vae", "Latente Mahalanobis", "roya_comun",
            dist_mahalanobis(z_va, medias, inv_cov), dist_mahalanobis(z_te, medias, inv_cov),
            dist_mahalanobis(z_in, medias, inv_cov), nat_roya)
    evaluar(filas, "2_latente_vae", "Latente kNN (k=5)", "roya_comun",
            dist_knn(z_tr, z_va), dist_knn(z_tr, z_te), dist_knn(z_tr, z_in), nat_roya)

    # Bloque 3: variantes reentrenadas del VAE
    variantes = [
        ("latente 32", dict(latente=32, beta=1.0, tam=128, perceptual=False)),
        ("latente 64", dict(latente=64, beta=1.0, tam=128, perceptual=False)),
        ("beta 0.1", dict(latente=128, beta=0.1, tam=128, perceptual=False)),
        ("beta 4.0", dict(latente=128, beta=4.0, tam=128, perceptual=False)),
        ("perceptual ResNet18", dict(latente=128, beta=1.0, tam=128, perceptual=True)),
        ("resolucion 256", dict(latente=128, beta=1.0, tam=256, perceptual=False)),
    ]
    for nombre, cfg in variantes:
        if cfg["tam"] == 256:
            xt, _ = cargar_dir(DATOS, "train", CONOCIDAS, 256)
            xv, _ = cargar_dir(DATOS, "val", CONOCIDAS, 256)
            xe, _ = cargar_dir(DATOS, "test", CONOCIDAS, 256)
            xi, _ = cargar_dir(DATOS, "test", ["roya_comun"], 256)
        else:
            xt, xv, xe, xi = x_tr, x_va, x_te, x_in
        m = entrenar_variante(xt, xv, dispositivo, **cfg)
        for modo, suf in [("mse", "MSE"), ("parche16", "Parche 16x16")]:
            evaluar(filas, "3_variantes_vae", f"{nombre} ({suf})", "roya_comun",
                    puntuar_reconstruccion(m, xv, dispositivo, modo),
                    puntuar_reconstruccion(m, xe, dispositivo, modo),
                    puntuar_reconstruccion(m, xi, dispositivo, modo), nat_roya)
        del m
        torch.cuda.empty_cache()

    # Bloque 4: ViT preentrenado de UD7 + rotacion con otras ineditas
    x224_tr, y224_tr = cargar_dir(DATOS, "train", CLASES, 224)
    x224_va, y224_va = cargar_dir(DATOS, "val", CLASES, 224)
    x224_te, y224_te = cargar_dir(DATOS, "test", CLASES, 224)
    z224_tr = embeddings_vit(x224_tr, dispositivo)
    z224_va = embeddings_vit(x224_va, dispositivo)
    z224_te = embeddings_vit(x224_te, dispositivo)

    for inedita in ("roya_comun", "tizon_norteno", "mancha_gris"):
        nat = nat_roya if inedita == "roya_comun" else None
        m_tr = y224_tr != inedita
        m_va = y224_va != inedita
        m_te_c = y224_te != inedita
        m_te_i = y224_te == inedita
        med, icov = ajustar_mahalanobis(z224_tr[m_tr], y224_tr[m_tr])
        evaluar(filas, "4_vit_ud7", "ViT Mahalanobis", inedita,
                dist_mahalanobis(z224_va[m_va], med, icov),
                dist_mahalanobis(z224_te[m_te_c], med, icov),
                dist_mahalanobis(z224_te[m_te_i], med, icov), nat)
        if inedita == "roya_comun":
            evaluar(filas, "4_vit_ud7", "ViT kNN (k=5)", inedita,
                    dist_knn(z224_tr[m_tr], z224_va[m_va]),
                    dist_knn(z224_tr[m_tr], z224_te[m_te_c]),
                    dist_knn(z224_tr[m_tr], z224_te[m_te_i]), nat)
        else:
            conoc = [c for c in CLASES if c != inedita]
            rt, _ = cargar_dir(DATOS, "train", conoc, 128)
            rv, _ = cargar_dir(DATOS, "val", conoc, 128)
            re, _ = cargar_dir(DATOS, "test", conoc, 128)
            ri, _ = cargar_dir(DATOS, "test", [inedita], 128)
            mr = entrenar_variante(rt, rv, dispositivo)
            evaluar(filas, "rotacion_vae", "VAE base (MSE)", inedita,
                    puntuar_reconstruccion(mr, rv, dispositivo, "mse"),
                    puntuar_reconstruccion(mr, re, dispositivo, "mse"),
                    puntuar_reconstruccion(mr, ri, dispositivo, "mse"))
            evaluar(filas, "rotacion_vae", "VAE base (Parche 16x16)", inedita,
                    puntuar_reconstruccion(mr, rv, dispositivo, "parche16"),
                    puntuar_reconstruccion(mr, re, dispositivo, "parche16"),
                    puntuar_reconstruccion(mr, ri, dispositivo, "parche16"))

    print(f"Listo en {(time.time() - t0) / 60:.1f} min -> {SALIDA_CSV}")


if __name__ == "__main__":
    main()
