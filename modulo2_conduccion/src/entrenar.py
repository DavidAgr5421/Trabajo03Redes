"""Entrenamiento de una configuración de CNN o Transfer Learning con parada temprana.

Dos modos (config modelos.yaml -> comun.modo_entrenamiento):
  - imagenes: entrena la red completa con las imágenes (aumentos en GPU).
  - cabeza  : entrena SOLO la cabeza densa del Transfer Learning sobre las características de la
              ResNet18 congeladas (resultados/features_resnet18.npz). No necesita imágenes;
              es el modo de la demostración cuando las imágenes no están en la máquina.
Todos los hiperparámetros salen de cfg_modelo (cnn/transfer) y cfg_comun (modelos.yaml: comun).
"""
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


def _crear_optimizador(grupos, cfg_modelo, cfg_comun):
    wd = float(cfg_modelo.get("weight_decay", 1e-4))
    nombre = C.elegir(str(cfg_modelo.get("optimizador", "adamw")).lower(), ("adamw", "adam", "sgd"), "optimizador")
    if nombre == "sgd":
        return torch.optim.SGD(grupos, momentum=float(cfg_comun.get("momentum_sgd", 0.9)), weight_decay=wd)
    if nombre == "adam":
        return torch.optim.Adam(grupos, weight_decay=wd)
    return torch.optim.AdamW(grupos, weight_decay=wd)


def _crear_scheduler(opt, cfg_comun, epocas):
    nombre = C.elegir(str(cfg_comun.get("scheduler", "cosine")).lower(), ("cosine", "none", "step"), "scheduler")
    if nombre == "none":
        return None
    if nombre == "step":
        return torch.optim.lr_scheduler.StepLR(opt, step_size=int(cfg_comun.get("step_size", 5)),
                                               gamma=float(cfg_comun.get("step_gamma", 0.5)))
    return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epocas))


def _bucle_epocas(model, opt, scheduler, epocas, paciencia, min_delta, epoca_entrenamiento, evaluar_val):
    """Épocas con parada temprana por F1 macro de validación. Deja el modelo con el mejor estado."""
    mejor_f1, mejor_epoca, mejor_state, sin_mejora, historial = -1.0, 0, None, 0, []
    for ep in range(1, epocas + 1):
        model.train()
        tr_loss, tr_acc = epoca_entrenamiento()
        if scheduler is not None:
            scheduler.step()
        va_loss, va_acc, va_f1 = evaluar_val()
        historial.append({"epoca": ep, "train_loss": tr_loss, "train_acc": tr_acc,
                          "val_loss": va_loss, "val_acc": va_acc, "val_f1_macro": va_f1})
        if va_f1 > mejor_f1 + min_delta:
            mejor_f1, mejor_epoca = va_f1, ep
            mejor_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            sin_mejora = 0
        else:
            sin_mejora += 1
            if sin_mejora >= paciencia:
                break
    if mejor_state is not None:
        model.load_state_dict(mejor_state)
    return mejor_f1, mejor_epoca, historial


def _resumen(familia, semilla, p_ent, p_tot, mejor_epoca, historial, mejor_f1, t0):
    return {
        "familia": familia,
        "semilla": semilla,
        "parametros_entrenables": p_ent,
        "parametros_totales": p_tot,
        "mejor_epoca": mejor_epoca,
        "epocas_corridas": len(historial),
        "val_f1_macro": mejor_f1,
        "val_acc": historial[mejor_epoca - 1]["val_acc"] if mejor_epoca > 0 else 0.0,
        "tiempo_s": round(time.time() - t0, 2),
        "historial": historial,
    }


def _guardar(res, model, familia, semilla, guardar_dir):
    guardar_dir = Path(guardar_dir)
    guardar_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), guardar_dir / f"{familia}_semilla{semilla}.pt")
    C.guardar_json({k: v for k, v in res.items() if k not in ("test_y", "test_pred", "test_prob")},
                   guardar_dir / f"historial_{familia}_semilla{semilla}.json")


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
    device = C.obtener_dispositivo(cfg_comun.get("dispositivo", "auto"))
    use_amp = bool(cfg_comun.get("amp", True)) and device.type == "cuda"

    if loaders is None:
        loaders = D.crear_dataloaders(
            cfg_datos,
            batch_size=int(cfg_modelo["batch_size"]),
            aug_strength=cfg_modelo.get("aug_strength", "medium"),
            num_workers=int(cfg_comun.get("num_workers", 0)),
        )
    dl_train, dl_val, dl_test, _ = loaders

    img_cfg = cfg_datos["imagen"]
    train_tf, eval_tf = D.construir_transformaciones_gpu(
        tamano=img_cfg["tamano"],
        mean=tuple(img_cfg["mean"]),
        std=tuple(img_cfg["std"]),
        aug_strength=cfg_modelo.get("aug_strength", "medium"),
        aumento=cfg_datos["aumento"],
    )

    n_clases = len(cfg_datos["clases"])
    model = M.crear_modelo(familia, cfg_modelo, n_clases=n_clases,
                           pretrained=bool(cfg_comun.get("preentrenado", True))).to(device)
    p_ent, p_tot = M.contar_parametros(model)

    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg_modelo.get("label_smoothing", 0.0)))

    if familia == "transfer":
        grupos = model.grupos_parametros(
            lr_backbone=float(cfg_modelo["lr_backbone"]),
            lr_head=float(cfg_modelo["lr_head"]),
        )
    else:
        grupos = [{"params": model.parameters(), "lr": float(cfg_modelo["lr"])}]
    opt = _crear_optimizador(grupos, cfg_modelo, cfg_comun)

    epocas = int(max_epocas or cfg_comun.get("max_epocas_final", 25))
    scheduler = _crear_scheduler(opt, cfg_comun, epocas)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    clip = cfg_comun.get("grad_clip")

    def epoca_entrenamiento():
        tr_loss, n_tr, tr_ys, tr_ps = 0.0, 0, [], []
        for x, y, _ in dl_train:
            x = train_tf(x.to(device, non_blocking=True))
            y = y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(x)
                loss = criterion(logits, y)
            scaler.scale(loss).backward()
            if clip:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), float(clip))
            scaler.step(opt)
            scaler.update()
            bs = y.size(0)
            tr_loss += float(loss.item()) * bs
            n_tr += bs
            tr_ys.append(y.cpu().numpy())
            tr_ps.append(logits.detach().argmax(dim=1).cpu().numpy())
        return tr_loss / max(1, n_tr), float(accuracy_score(np.concatenate(tr_ys), np.concatenate(tr_ps)))

    def evaluar_val():
        va_loss, va_acc, va_f1, *_ = _evaluar_loader(model, dl_val, criterion, device, eval_tf, use_amp)
        return va_loss, va_acc, va_f1

    mejor_f1, mejor_epoca, historial = _bucle_epocas(
        model, opt, scheduler, epocas, int(cfg_comun.get("paciencia", 5)),
        float(cfg_comun.get("min_delta", 1e-4)), epoca_entrenamiento, evaluar_val)

    res = _resumen(familia, semilla, p_ent, p_tot, mejor_epoca, historial, mejor_f1, t0)

    if evaluar_test:
        te_loss, te_acc, te_f1, te_y, te_pred, te_prob = _evaluar_loader(
            model, dl_test, criterion, device, eval_tf, use_amp
        )
        res.update(test_loss=te_loss, test_acc=te_acc, test_f1_macro=te_f1,
                   test_y=te_y, test_pred=te_pred, test_prob=te_prob)

    if guardar_dir is not None:
        _guardar(res, model, familia, semilla, guardar_dir)
    return res, model


def entrenar_cabeza(
    cfg_modelo: dict,
    cfg_datos: dict,
    cfg_comun: dict,
    feats: dict,
    semilla: int = 0,
    max_epocas: int | None = None,
    guardar_dir: Path | None = None,
    evaluar_test: bool = True,
):
    """Entrena solo la cabeza densa del Transfer sobre características ResNet18 congeladas.

    feats = salida de caracteristicas.cargar(): feats['X'][split] (N,512) y feats['df'][split]['clase_idx'].
    Equivale a unfreeze_blocks=0 y sin aumento de datos. Usa dropout, unidades_cabeza, lr_head,
    weight_decay, batch_size, label_smoothing, optimizador, scheduler, paciencia y épocas del config.
    """
    t0 = time.time()
    C.fijar_semilla(semilla)
    device = C.obtener_dispositivo(cfg_comun.get("dispositivo", "auto"))
    X = {sp: torch.tensor(feats["X"][sp], dtype=torch.float32, device=device) for sp in ("train", "val", "test")}
    y = {sp: torch.tensor(feats["df"][sp]["clase_idx"].to_numpy(), dtype=torch.long, device=device)
         for sp in ("train", "val", "test")}
    n_clases = len(cfg_datos["clases"])
    head = M.crear_cabeza(X["train"].shape[1], float(cfg_modelo["dropout"]),
                          int(cfg_modelo.get("unidades_cabeza", 128)),
                          float(cfg_modelo.get("dropout2_factor", 0.5)), n_clases).to(device)
    p_ent, p_tot = M.contar_parametros(head)
    criterion = nn.CrossEntropyLoss(label_smoothing=float(cfg_modelo.get("label_smoothing", 0.0)))
    opt = _crear_optimizador([{"params": head.parameters(), "lr": float(cfg_modelo["lr_head"])}],
                             cfg_modelo, cfg_comun)
    epocas = int(max_epocas or cfg_comun.get("max_epocas_final", 25))
    scheduler = _crear_scheduler(opt, cfg_comun, epocas)
    bs = int(cfg_modelo["batch_size"])
    clip = cfg_comun.get("grad_clip")
    gen = torch.Generator(device="cpu").manual_seed(int(semilla))

    def evaluar(sp):
        head.eval()
        with torch.no_grad():
            logits = head(X[sp])
            loss = float(criterion(logits, y[sp]).item())
            pred = logits.argmax(dim=1).cpu().numpy()
        yt = y[sp].cpu().numpy()
        return (loss, float(accuracy_score(yt, pred)),
                float(f1_score(yt, pred, average="macro", zero_division=0)), logits)

    def epoca_entrenamiento():
        perm = torch.randperm(len(X["train"]), generator=gen).to(device)
        tot, n, ok = 0.0, 0, 0
        for i in range(0, len(perm), bs):
            idx = perm[i:i + bs]
            opt.zero_grad(set_to_none=True)
            logits = head(X["train"][idx])
            loss = criterion(logits, y["train"][idx])
            loss.backward()
            if clip:
                torch.nn.utils.clip_grad_norm_(head.parameters(), float(clip))
            opt.step()
            tot += float(loss.item()) * len(idx)
            n += len(idx)
            ok += int((logits.argmax(dim=1) == y["train"][idx]).sum().item())
        return tot / max(1, n), ok / max(1, n)

    def evaluar_val():
        return evaluar("val")[:3]

    mejor_f1, mejor_epoca, historial = _bucle_epocas(
        head, opt, scheduler, epocas, int(cfg_comun.get("paciencia", 5)),
        float(cfg_comun.get("min_delta", 1e-4)), epoca_entrenamiento, evaluar_val)
    res = _resumen("transfer", semilla, p_ent, p_tot, mejor_epoca, historial, mejor_f1, t0)

    if evaluar_test:
        te_loss, te_acc, te_f1, logits = evaluar("test")
        prob = torch.softmax(logits.float(), dim=1).cpu().numpy()
        res.update(test_loss=te_loss, test_acc=te_acc, test_f1_macro=te_f1,
                   test_y=y["test"].cpu().numpy(), test_pred=prob.argmax(axis=1), test_prob=prob)
    if guardar_dir is not None:
        _guardar(res, head, "transfer_cabeza", semilla, guardar_dir)
    return res, head
