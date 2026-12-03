"""Modelos neurais em PyTorch (MLP, LeNet-5, CNN da equipe), aumento de dados e benchmark CPU."""

from __future__ import annotations

import time
from pathlib import Path
import numpy as np
from scipy import ndimage
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import SEED


class MLP(nn.Module):
    """Linha de base MLP sobre os 784 pixels normalizados."""

    def __init__(self, unidades: int = 256, dropout: float = 0.2) -> None:
        super().__init__()
        self.unidades = unidades
        self.dropout_p = dropout
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, unidades),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(unidades, unidades // 2),
            nn.ReLU(),
            nn.Linear(unidades // 2, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class LeNet5(nn.Module):
    """LeNet-5 (LeCun et al., 1998) com simplificações modernas declaradas:
    ReLU no lugar de tanh, MaxPool2d no lugar de subamostragem treinável,
    conexão completa S2->C3 e saída linear+CrossEntropy(softmax) no lugar de RBF.
    Mantém exatamente 61.706 parâmetros.
    """

    def __init__(self) -> None:
        super().__init__()
        self.pad = nn.ZeroPad2d(2)  # 28x28 -> 32x32
        self.C1 = nn.Conv2d(1, 6, kernel_size=5)  # 28x28x6 (156 params)
        self.S2 = nn.MaxPool2d(2)  # 14x14x6
        self.C3 = nn.Conv2d(6, 16, kernel_size=5)  # 10x10x16 (2416 params)
        self.S4 = nn.MaxPool2d(2)  # 5x5x16
        self.C5 = nn.Conv2d(16, 120, kernel_size=5)  # 1x1x120 (48120 params)
        self.F6 = nn.Linear(120, 84)  # 10164 params
        self.Saida = nn.Linear(84, 10)  # 850 params

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.pad(x)
        x = self.S2(F.relu(self.C1(x)))
        x = self.S4(F.relu(self.C3(x)))
        x = F.relu(self.C5(x))
        x = x.view(x.size(0), -1)
        x = F.relu(self.F6(x))
        return self.Saida(x)


class CNNEquipe(nn.Module):
    """CNN autoral compacta projetada para generalizar no quadro e rodar em <= 20 ms/lote30 em CPU.

    Arquitetura justificada:
    - Bloco 1 (Conv 3x3x16 + BN + ReLU + MaxPool 2x2): bordas e traços finos locais (28->14).
    - Bloco 2 (Conv 3x3x32 + BN + ReLU + MaxPool 2x2): cantos, curvas e junções (14->7).
    - Bloco 3 (Conv 3x3x48 valid + BN + ReLU + MaxPool 2x2): partes estruturais (7->5->2x2x48).
    - Flatten (192) preserva orientação espacial (crucial para 6 vs 9), seguido de Linear(48) + Dropout + Linear(10).
    """

    def __init__(self, dropout: float = 0.25) -> None:
        super().__init__()
        self.dropout_p = dropout
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 48, kernel_size=3, padding=0, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(48 * 2 * 2, 48),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(48, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


def contar_parametros(modelo: nn.Module) -> int:
    return int(sum(p.numel() for p in modelo.parameters()))


def construir_mlp(unidades: int = 256, dropout: float = 0.2) -> MLP:
    return MLP(unidades=unidades, dropout=dropout)


def construir_lenet5() -> LeNet5:
    return LeNet5()


def construir_cnn_equipe(dropout: float = 0.25) -> CNNEquipe:
    return CNNEquipe(dropout=dropout)


def salvar_modelo(modelo: nn.Module, path: str | Path, arch: str, kwargs: dict | None = None) -> None:
    payload = {
        "arch": arch,
        "kwargs": kwargs or {},
        "state_dict": modelo.state_dict(),
    }
    torch.save(payload, str(path))


def carregar_modelo(path: str | Path) -> nn.Module:
    payload = torch.load(str(path), map_location="cpu", weights_only=True)
    arch = payload["arch"]
    kwargs = payload.get("kwargs", {})
    if arch == "MLP":
        m = construir_mlp(**kwargs)
    elif arch == "LeNet5":
        m = construir_lenet5()
    elif arch == "CNNEquipe":
        m = construir_cnn_equipe(**kwargs)
    else:
        raise ValueError(f"Arquitetura desconhecida: {arch}")
    m.load_state_dict(payload["state_dict"])
    m.eval()
    return m


def aumentar_imagem(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Aumento de dados orientado ao quadro branco (Seção 4.3, item 4)."""
    ang = np.deg2rad(rng.uniform(-14, 14))
    esc = rng.uniform(0.84, 1.16)
    cis = rng.uniform(-0.22, 0.22)
    ty, tx = rng.uniform(-2.2, 2.2, size=2)
    rot = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    shear = np.array([[1.0, cis], [0.0, 1.0]])
    M = np.linalg.inv(esc * (rot @ shear))
    c = np.array([13.5, 13.5])
    off = c - M @ c - M @ np.array([ty, tx])
    out = ndimage.affine_transform(img, M, offset=off, order=1, mode="constant", cval=0.0)

    if rng.random() < 0.5:
        dx = ndimage.gaussian_filter(rng.uniform(-1, 1, out.shape), 4.0) * 28.0
        dy = ndimage.gaussian_filter(rng.uniform(-1, 1, out.shape), 4.0) * 28.0
        yy, xx = np.meshgrid(np.arange(28), np.arange(28), indexing="ij")
        out = ndimage.map_coordinates(out, [yy + dy, xx + dx], order=1, mode="constant")

    if rng.random() < 0.55:
        if rng.random() < 0.5:
            out = ndimage.grey_erosion(out, size=(2, 2))
        else:
            out = ndimage.grey_dilation(out, size=(2, 2))

    if rng.random() < 0.45:
        out = ndimage.gaussian_filter(out, rng.uniform(0.3, 1.0))

    if rng.random() < 0.45:
        out = out + rng.normal(0, rng.uniform(0.01, 0.08), out.shape)

    return np.clip(out, 0.0, 1.0).astype("float32")


def gerar_aumentado(
    x: np.ndarray, y: np.ndarray, copias: int = 2, seed: int = SEED
) -> tuple[np.ndarray, np.ndarray]:
    """Gera `copias` versões aumentadas de cada imagem (formato N, 28, 28, 1)."""
    rng_a = np.random.default_rng(seed)
    xs = np.empty((copias * len(x), 28, 28, 1), dtype="float32")
    k = 0
    for _ in range(copias):
        for i in range(len(x)):
            xs[k, :, :, 0] = aumentar_imagem(x[i, :, :, 0], rng_a)
            k += 1
    return xs, np.tile(y, copias)


def criar_preditor_rapido(modelo: nn.Module):
    """Cria função de inferência CPU rápida com `torch.inference_mode()` retornando softmax P(c|x)."""
    modelo = modelo.to("cpu").eval()

    def predizer(x_np: np.ndarray) -> np.ndarray:
        if len(x_np) == 0:
            return np.empty((0, 10), dtype="float32")
        arr = np.asarray(x_np, dtype="float32")
        if arr.ndim == 4 and arr.shape[-1] == 1:
            arr = np.transpose(arr, (0, 3, 1, 2))
        elif arr.ndim == 3:
            arr = arr[:, None, :, :]
        with torch.inference_mode():
            t = torch.from_numpy(np.ascontiguousarray(arr))
            logits = modelo(t)
            probs = F.softmax(logits, dim=1).numpy()
        return probs

    _ = predizer(np.zeros((1, 28, 28, 1), dtype="float32"))
    return predizer


def medir_tempo_lote30(
    modelo: nn.Module, x_amostra: np.ndarray, lote: int = 30, reps: int = 200
) -> tuple[float, float]:
    """Mede latência média em CPU (ms) para um lote de 30 recortes e por dígito."""
    predizer = criar_preditor_rapido(modelo)
    xb = np.asarray(x_amostra[:lote], dtype="float32")
    if len(xb) < lote:
        xb = np.resize(xb, (lote, 28, 28, 1)).astype("float32")

    for _ in range(25):
        predizer(xb)

    t0 = time.perf_counter()
    for _ in range(reps):
        predizer(xb)
    ms_lote = (time.perf_counter() - t0) / reps * 1000.0
    return ms_lote, ms_lote / lote
