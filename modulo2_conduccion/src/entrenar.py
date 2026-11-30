"""Entrenamiento de una configuración de CNN o Transfer Learning con parada temprana."""
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score

import comun_m2 as C
import datos_imagen as D
import modelos as M


def _evaluar_loader(model, loader, criterion, device, eval_tf, use_amp=True):
    model.eval()
    loss_sum = 0.0
    n_total = 0
    ys, preds, probs_all = [], [], []
    with torch.no_grad():
        for x, y, _ in loader:
            x = eval_tf(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=(use_amp and device.type == "cuda")):
                logits = model(x)
                loss = criterion(logits, y)
            bs = y.size(0)
            loss_sum += float(loss.item()) * bs
            n_total += bs
            probs = torch.softmax(logits.float(), dim=1)
            ys.append(y.cpu().numpy())
            preds.append(probs.argmax(dim=1).cpu().numpy())
            probs_all.append(probs.cpu().numpy())
    y_true = np.concatenate(ys)
    y_pred = np.concatenate(preds)
    y_prob = np.concatenate(probs_all)
    acc = float(accuracy_score(y_true, y_pred))
    f1m = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    return loss_sum / max(1, n_total), acc, f1m, y_true, y_pred, y_prob


def entrenar_una_corrida(
    familia: str,
    cfg_modelo: dict,
    cfg_datos: dict,
    cfg_comun: dict,
    semilla: int = 0,
    max_epocas: int | None = None,
    guardar_dir: Path | None = None,
    evaluar_test: bool = True,
    loaders=None,
):
    """Entrena un modelo (cnn o transfer) con parada temprana por F1 macro en validación."""
    t0 = time.time()
    C.fijar_semilla(semilla)
    device = C.obtener_dispositivo("auto")
    use_amp = bool(cfg_comun.get("amp", True)) and device.type == "cuda"

    if loaders is None:
        dl_train, dl_val, dl_test, df_part = D.crear_dataloaders(
            cfg_datos,
            batch_size=int(cfg_modelo["batch_size"]),
            aug_strength=cfg_modelo.get("aug_strength", "medium"),
            num_workers=int(cfg_comun.get("num_workers", 4)),
        )
    else:
        dl_train, dl_val, dl_test, df_part = loaders

    img_cfg = cfg_datos["imagen"]
    train_tf, eval_tf = D.construir_transformaciones_gpu(
        tamano=img_cfg["tamano"],
        mean=tuple(img_cfg["mean"]),
        std=tuple(img_cfg["std"]),
        aug_strength=cfg_modelo.get("aug_strength", "medium"),
    )

    n_clases = len(cfg_datos["clases"])
    model = M.crear_modelo(familia, cfg_modelo, n_clases=n_clases, pretrained=True).to(device)
    p_ent, p_tot = M.contar_parametros(model)

    # Pesos de clase inversos moderados o entropía cruzada con label smoothing
    ls = float(cfg_modelo.get("label_smoothing", 0.0))
    criterion = nn.CrossEntropyLoss(label_smoothing=ls)

    wd = float(cfg_modelo.get("weight_decay", 1e-4))
    opt_name = cfg_modelo.get("optimizador", "adamw").lower()
    if familia == "transfer":
        grupos = model.grupos_parametros(
            lr_backbone=float(cfg_modelo["lr_backbone"]),
            lr_head=float(cfg_modelo["lr_head"]),
        )
    else:
        grupos = [{"params": model.parameters(), "lr": float(cfg_modelo["lr"])}]

    if opt_name == "sgd":
        opt = torch.optim.SGD(grupos, momentum=0.9, weight_decay=wd)
    elif opt_name == "adam":
        opt = torch.optim.Adam(grupos, weight_decay=wd)
    else:
        opt = torch.optim.AdamW(grupos, weight_decay=wd)

    epocas = int(max_epocas or cfg_comun.get("max_epocas_final", 25))
    paciencia = int(cfg_comun.get("paciencia", 5))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epocas))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    mejor_f1 = -1.0
    mejor_epoca = 0
    mejor_state = None
    sin_mejora = 0
    historial = []

    for ep in range(1, epocas + 1):
        model.train()
        tr_loss = 0.0
        n_tr = 0
        tr_ys, tr_ps = [], []
        for x, y, _ in dl_train:
            x = train_tf(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            bs = y.size(0)
            tr_loss += float(loss.item()) * bs
            n_tr += bs
            tr_ys.append(y.cpu().numpy())
            tr_ps.append(logits.detach().argmax(dim=1).cpu().numpy())
        scheduler.step()

        tr_loss /= max(1, n_tr)
        tr_acc = float(accuracy_score(np.concatenate(tr_ys), np.concatenate(tr_ps)))
        va_loss, va_acc, va_f1, _, _, _ = _evaluar_loader(model, dl_val, criterion, device, eval_tf, use_amp)

        historial.append({
            "epoca": ep,
            "train_loss": tr_loss,
            "train_acc": tr_acc,
            "val_loss": va_loss,
            "val_acc": va_acc,
            "val_f1_macro": va_f1,
        })

        if va_f1 > mejor_f1 + 1e-4:
            mejor_f1 = va_f1
            mejor_epoca = ep
            mejor_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break

    if mejor_state is not None:
        model.load_state_dict(mejor_state)

    tiempo_s = time.time() - t0
    res = {
        "familia": familia,
        "semilla": semilla,
        "parametros_entrenables": p_ent,
        "parametros_totales": p_tot,
        "mejor_epoca": mejor_epoca,
        "epocas_corridas": len(historial),
        "val_f1_macro": mejor_f1,
        "val_acc": historial[mejor_epoca - 1]["val_acc"] if mejor_epoca > 0 else 0.0,
        "tiempo_s": round(tiempo_s, 2),
        "historial": historial,
    }

    if evaluar_test:
        te_loss, te_acc, te_f1, te_y, te_pred, te_prob = _evaluar_loader(
            model, dl_test, criterion, device, eval_tf, use_amp
        )
        res["test_loss"] = te_loss
        res["test_acc"] = te_acc
        res["test_f1_macro"] = te_f1
        res["test_y"] = te_y
        res["test_pred"] = te_pred
        res["test_prob"] = te_prob

    if guardar_dir is not None:
        guardar_dir = Path(guardar_dir)
        guardar_dir.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), guardar_dir / f"{familia}_semilla{semilla}.pt")
        C.guardar_json({k: v for k, v in res.items() if k not in ("test_y", "test_pred", "test_prob")},
                       guardar_dir / f"historial_{familia}_semilla{semilla}.json")

    return res, model
