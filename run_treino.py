"""Treinamento reproduzível e avaliação E1 no MNIST (MLP, LeNet-5, CNN sem/com aumento)."""

from __future__ import annotations

import copy
import json
import os
import random
import time

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from torchvision import datasets

from src.config import (
    AUG_COPIES,
    BATCH_SIZE,
    DIR_MODELOS,
    DIR_RESULTADOS,
    EPOCHS,
    LR,
    ORCAMENTO_LOTE30_MS,
    PATIENCE,
    RAIZ,
    SEED,
    VAL_SIZE,
)
from src.modelos import (
    construir_cnn_equipe,
    construir_lenet5,
    construir_mlp,
    contar_parametros,
    criar_preditor_rapido,
    gerar_aumentado,
    medir_tempo_lote30,
    salvar_modelo,
)


def configurar_semente(seed: int = SEED) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _para_tensor_nchw(x_nhwc: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(np.transpose(x_nhwc, (0, 3, 1, 2))))


def avaliar_modelo(modelo: nn.Module, x_nhwc: np.ndarray, y: np.ndarray, lote: int = 512) -> tuple[float, float]:
    modelo.eval()
    criterio = nn.CrossEntropyLoss(reduction="sum")
    ds = TensorDataset(_para_tensor_nchw(x_nhwc), torch.from_numpy(y.astype("int64")))
    dl = DataLoader(ds, batch_size=lote, shuffle=False)
    soma_loss = 0.0
    acertos = 0
    with torch.inference_mode():
        for xb, yb in dl:
            logits = modelo(xb)
            soma_loss += float(criterio(logits, yb).item())
            acertos += int((logits.argmax(dim=1) == yb).sum().item())
    n = len(y)
    return soma_loss / n, acertos / n


def treinar_modelo(
    modelo: nn.Module,
    x_tr: np.ndarray,
    y_tr: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epocas: int = EPOCHS,
    lote: int = BATCH_SIZE,
    verbose: bool = True,
) -> dict:
    criterio = nn.CrossEntropyLoss()
    opt = torch.optim.Adam(modelo.parameters(), lr=LR)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(
        opt, mode="min", factor=0.5, patience=2, min_lr=1e-5
    )

    gen = torch.Generator().manual_seed(SEED)
    ds_tr = TensorDataset(_para_tensor_nchw(x_tr), torch.from_numpy(y_tr.astype("int64")))
    dl_tr = DataLoader(ds_tr, batch_size=lote, shuffle=True, generator=gen)

    hist = {"loss": [], "accuracy": [], "val_loss": [], "val_accuracy": []}
    melhor_val_loss = float("inf")
    melhor_pesos = copy.deepcopy(modelo.state_dict())
    sem_melhora = 0

    for ep in range(1, epocas + 1):
        modelo.train()
        soma_loss = 0.0
        acertos = 0
        total = 0
        for xb, yb in dl_tr:
            opt.zero_grad()
            logits = modelo(xb)
            loss = criterio(logits, yb)
            loss.backward()
            opt.step()

            bs = xb.size(0)
            soma_loss += float(loss.item()) * bs
            acertos += int((logits.argmax(dim=1) == yb).sum().item())
            total += bs

        tr_loss = soma_loss / total
        tr_acc = acertos / total
        val_loss, val_acc = avaliar_modelo(modelo, x_val, y_val)
        sched.step(val_loss)

        hist["loss"].append(float(tr_loss))
        hist["accuracy"].append(float(tr_acc))
        hist["val_loss"].append(float(val_loss))
        hist["val_accuracy"].append(float(val_acc))

        if verbose:
            lr_atual = opt.param_groups[0]["lr"]
            print(
                f"  Ep {ep:02d}/{epocas} | loss={tr_loss:.4f} acc={tr_acc:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} | lr={lr_atual:.1e}"
            )

        if val_loss < melhor_val_loss - 1e-5:
            melhor_val_loss = val_loss
            melhor_pesos = copy.deepcopy(modelo.state_dict())
            sem_melhora = 0
        else:
            sem_melhora += 1
            if sem_melhora >= PATIENCE:
                if verbose:
                    print(f"  EarlyStopping na época {ep}.")
                break

    modelo.load_state_dict(melhor_pesos)
    modelo.eval()
    return hist


def deslocar_horizontal(x: np.ndarray, d: int) -> np.ndarray:
    if d == 0:
        return x.copy()
    out = np.zeros_like(x)
    out[:, :, d:, :] = x[:, :, :-d, :]
    return out


def main() -> None:
    configurar_semente(SEED)
    DIR_MODELOS.mkdir(parents=True, exist_ok=True)
    DIR_RESULTADOS.mkdir(parents=True, exist_ok=True)

    print("PyTorch:", torch.__version__, "| Threads CPU:", torch.get_num_threads())
    print("Carregando MNIST via torchvision.datasets.MNIST...")
    ds_full = datasets.MNIST(root=str(RAIZ / "dados_mnist"), train=True, download=True)
    ds_test = datasets.MNIST(root=str(RAIZ / "dados_mnist"), train=False, download=True)

    x_full = (ds_full.data.numpy().astype("float32") / 255.0)[..., None]
    y_full = ds_full.targets.numpy().astype("int64")
    x_test = (ds_test.data.numpy().astype("float32") / 255.0)[..., None]
    y_test = ds_test.targets.numpy().astype("int64")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(x_full))
    idx_val, idx_tr = perm[:VAL_SIZE], perm[VAL_SIZE:]
    x_train, y_train = x_full[idx_tr], y_full[idx_tr]
    x_val, y_val = x_full[idx_val], y_full[idx_val]
    print(f"Splits: treino={x_train.shape}, val={x_val.shape}, teste={x_test.shape}")

    # 1. MLP (busca simples de largura na validação)
    print("\n=== 1. MLP (linha de base) ===")
    busca_mlp = []
    for u in [128, 256, 512]:
        configurar_semente(SEED)
        m = construir_mlp(u)
        h = treinar_modelo(m, x_train, y_train, x_val, y_val, epocas=8, lote=256, verbose=False)
        busca_mlp.append((u, min(h["val_loss"]), max(h["val_accuracy"])))
    df_mlp = pd.DataFrame(busca_mlp, columns=["unidades", "val_loss", "val_acc"])
    melhor_u = int(df_mlp.sort_values("val_loss").iloc[0]["unidades"])
    print("Busca MLP:\n", df_mlp.round(4).to_string(index=False))
    print("Unidades escolhidas:", melhor_u)

    configurar_semente(SEED)
    mlp = construir_mlp(melhor_u)
    hist_mlp = treinar_modelo(mlp, x_train, y_train, x_val, y_val, epocas=EPOCHS, lote=BATCH_SIZE)

    # 2. LeNet-5 (referência histórica)
    print("\n=== 2. LeNet-5 ===")
    configurar_semente(SEED)
    lenet = construir_lenet5()
    esperado_lenet = {"C1": 156, "C3": 2416, "C5": 48120, "F6": 10164, "Saida": 850}
    conf_lenet = {}
    for nome_camada, exp_p in esperado_lenet.items():
        camada = getattr(lenet, nome_camada)
        real_p = int(sum(p.numel() for p in camada.parameters()))
        conf_lenet[nome_camada] = {"esperado": exp_p, "real": real_p, "ok": exp_p == real_p}
        print(f"  {nome_camada:6s}: esperado={exp_p:6d} | real={real_p:6d}")
    print(f"  Total LeNet-5: {contar_parametros(lenet)} parâmetros")
    hist_lenet = treinar_modelo(lenet, x_train, y_train, x_val, y_val, epocas=EPOCHS, lote=BATCH_SIZE)

    # 3. CNN da equipe (busca de dropout na validação)
    print("\n=== 3. CNN da Equipe (busca dropout + aumento de dados) ===")
    busca_cnn = []
    for d in [0.2, 0.25, 0.35]:
        configurar_semente(SEED)
        m = construir_cnn_equipe(dropout=d)
        h = treinar_modelo(m, x_train, y_train, x_val, y_val, epocas=6, lote=256, verbose=False)
        busca_cnn.append((d, min(h["val_loss"]), max(h["val_accuracy"])))
    df_cnn = pd.DataFrame(busca_cnn, columns=["dropout", "val_loss", "val_acc"])
    melhor_d = float(df_cnn.sort_values("val_loss").iloc[0]["dropout"])
    print("Busca CNN:\n", df_cnn.round(4).to_string(index=False))
    print("Dropout escolhido:", melhor_d)

    # Controle sem aumento
    configurar_semente(SEED)
    cnn_sem = construir_cnn_equipe(dropout=melhor_d)
    hist_cnn_sem = treinar_modelo(
        cnn_sem, x_train, y_train, x_val, y_val, epocas=EPOCHS, lote=BATCH_SIZE
    )

    # Aumento de dados orientado ao quadro (apenas no treino)
    t0 = time.perf_counter()
    x_aug, y_aug = gerar_aumentado(x_train, y_train, copias=AUG_COPIES, seed=SEED)
    print(f"Aumento de dados gerado: {len(x_aug)} imagens em {time.perf_counter() - t0:.1f}s")
    x_train_aug = np.concatenate([x_train, x_aug], axis=0)
    y_train_aug = np.concatenate([y_train, y_aug], axis=0)

    perm_aug = np.random.default_rng(SEED).permutation(len(x_train_aug))
    x_train_aug = x_train_aug[perm_aug]
    y_train_aug = y_train_aug[perm_aug]

    configurar_semente(SEED)
    cnn_eq = construir_cnn_equipe(dropout=melhor_d)
    hist_cnn_eq = treinar_modelo(
        cnn_eq, x_train_aug, y_train_aug, x_val, y_val, epocas=16, lote=256
    )

    # Salvar pesos
    salvar_modelo(mlp, DIR_MODELOS / "mlp_mnist.pt", "MLP", {"unidades": melhor_u, "dropout": 0.2})
    salvar_modelo(lenet, DIR_MODELOS / "lenet5_mnist.pt", "LeNet5")
    salvar_modelo(cnn_sem, DIR_MODELOS / "cnn_sem_aumento_mnist.pt", "CNNEquipe", {"dropout": melhor_d})
    salvar_modelo(cnn_eq, DIR_MODELOS / "cnn_equipe_mnist.pt", "CNNEquipe", {"dropout": melhor_d})

    modelos = {
        "MLP": mlp,
        "LeNet-5": lenet,
        "CNN_sem_aumento": cnn_sem,
        "CNN_Equipe": cnn_eq,
    }
    historicos = {
        "MLP": hist_mlp,
        "LeNet-5": hist_lenet,
        "CNN_sem_aumento": hist_cnn_sem,
        "CNN_Equipe": hist_cnn_eq,
    }

    resumo_e1 = []
    for nome, mod in modelos.items():
        loss_t, acc_t = avaliar_modelo(mod, x_test, y_test)
        ms_lote, ms_dig = medir_tempo_lote30(mod, x_val, lote=30, reps=200)
        resumo_e1.append(
            {
                "modelo": nome,
                "parametros": contar_parametros(mod),
                "teste_perda": round(float(loss_t), 4),
                "teste_acuracia": round(float(acc_t), 4),
                "ms_lote30": round(float(ms_lote), 3),
                "ms_por_digito": round(float(ms_dig), 4),
                "cabe_em_20ms": bool(ms_lote <= ORCAMENTO_LOTE30_MS),
            }
        )

    print("\n=== RESUMO E1 (TESTE MNIST + LATÊNCIA CPU) ===")
    print(pd.DataFrame(resumo_e1).to_string(index=False))

    deslocs = list(range(7))
    deslocamento_res = {nome: [] for nome in modelos}
    for d in deslocs:
        xd = deslocar_horizontal(x_test, d)
        for nome, mod in modelos.items():
            _, acc_d = avaliar_modelo(mod, xd, y_test)
            deslocamento_res[nome].append(round(float(acc_d), 4))

    print("\n=== TESTE DE DESLOCAMENTO (0..6 px) ===")
    print(pd.DataFrame(deslocamento_res, index=deslocs).to_string())

    predizer_eq = criar_preditor_rapido(cnn_eq)
    probs_mnist = np.concatenate(
        [predizer_eq(x_test[i : i + 512]) for i in range(0, len(x_test), 512)], axis=0
    )
    pred_mnist = probs_mnist.argmax(axis=1)
    cm_mnist = confusion_matrix(y_test, pred_mnist)
    rep_mnist = classification_report(y_test, pred_mnist, output_dict=True)

    saida = {
        "seed": SEED,
        "framework": f"PyTorch {torch.__version__}",
        "splits": {"treino": int(len(x_train)), "validacao": int(len(x_val)), "teste": int(len(x_test))},
        "mlp_unidades": melhor_u,
        "cnn_dropout": melhor_d,
        "lenet_conferencia": conf_lenet,
        "resumo_e1": resumo_e1,
        "historicos": historicos,
        "deslocamento_0_6": {"deslocamentos": deslocs, "acuracias": deslocamento_res},
        "mnist_cm_cnn_equipe": cm_mnist.tolist(),
        "mnist_report_cnn_equipe": rep_mnist,
    }
    with open(DIR_RESULTADOS / "e1_treino.json", "w", encoding="utf-8") as f:
        json.dump(saida, f, indent=2, ensure_ascii=False)
    print(f"\nSalvo em {DIR_RESULTADOS / 'e1_treino.json'}")


if __name__ == "__main__":
    main()
