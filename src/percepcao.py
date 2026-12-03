"""Percepção com visão computacional: modelo pinhole, pré-processamento, segmentação e normalização MNIST."""

from __future__ import annotations

from dataclasses import dataclass
import math
import cv2
import numpy as np
from scipy import ndimage

from src.config import (
    ADAPTIVE_BLOCK_SIZE,
    ADAPTIVE_C_PADRAO,
    BLUR_KSIZE,
    DIGITO_ALTURA_CM,
    MAX_ASPECT,
    MAX_COMP_H_RATIO,
    MAX_DENSIDADE,
    MAX_FRAG_GAP_X_RATIO,
    MAX_FRAG_GAP_Y_RATIO,
    MIN_ASPECT,
    MIN_COMP_AREA,
    MIN_COMP_H,
    MIN_DENSIDADE,
    PINHOLE_FOV_H_DEG,
    PINHOLE_W,
    SEPARAR_PROPORCAO_MIN,
    TRACO_ESPESSURA_CM,
)


@dataclass
class DeteccaoSegmento:
    """Um candidato a dígito segmentado e normalizado para 28x28."""

    bbox: tuple[int, int, int, int]  # (x, y, w, h) em coordenadas do quadro completo
    recorte_28: np.ndarray  # float32 (28, 28, 1) no intervalo [0, 1]
    linha: int = 0


def estimar_altura_pinhole(
    w_px: int = PINHOLE_W,
    fov_h_deg: float = PINHOLE_FOV_H_DEG,
    altura_cm: float = DIGITO_ALTURA_CM,
    traco_cm: float = TRACO_ESPESSURA_CM,
    distancias_m: tuple[float, ...] = (1.5, 3.0),
) -> list[dict]:
    """Calcula projeção em pixels pelo modelo de câmera pinhole (Seção 4.4, item 1)."""
    f_px = (w_px / 2.0) / math.tan(math.radians(fov_h_deg / 2.0))
    resultados = []
    for z_m in distancias_m:
        z_cm = z_m * 100.0
        h_px = f_px * (altura_cm / z_cm)
        t_px = f_px * (traco_cm / z_cm)
        # Espessura após redimensionar h_px -> 20 px (padrão MNIST)
        t_mnist_px = t_px * (20.0 / h_px) if h_px > 0 else 0.0
        resultados.append(
            {
                "distancia_m": z_m,
                "f_px": round(f_px, 2),
                "altura_digito_px": round(h_px, 2),
                "espessura_traco_px": round(t_px, 2),
                "espessura_em_20px": round(t_mnist_px, 2),
            }
        )
    return resultados


def preprocessar_quadro(
    roi_bgr: np.ndarray,
    c_adapt: int = ADAPTIVE_C_PADRAO,
    block_size: int = ADAPTIVE_BLOCK_SIZE,
    usar_otsu: bool = False,
) -> dict[str, np.ndarray]:
    """Converte ROI para cinza, suaviza, binariza (traço branco/fundo preto) e aplica morfologia."""
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY) if roi_bgr.ndim == 3 else roi_bgr.copy()
    blur = cv2.GaussianBlur(gray, (BLUR_KSIZE, BLUR_KSIZE), 0)

    if usar_otsu:
        _, bin_inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    else:
        bs = block_size if block_size % 2 == 1 else block_size + 1
        bin_inv = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY_INV,
            bs,
            c_adapt,
        )

    # Núcleo 3x3 justificado pela espessura do traço a 3 m (~1,8-2,5 px) e a 1,5 m (~3,7-5 px)
    kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2, 2))
    kernel_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))

    limpa = cv2.morphologyEx(bin_inv, cv2.MORPH_OPEN, kernel_open, iterations=1)
    limpa = cv2.morphologyEx(limpa, cv2.MORPH_CLOSE, kernel_close, iterations=1)
    # Leve dilatação mantém traços finos (especialmente a 3 m) contínuos antes do recorte 20x20
    limpa = cv2.dilate(limpa, kernel_open, iterations=1)

    return {
        "gray": gray,
        "blur": blur,
        "binaria_bruta": bin_inv,
        "binaria": limpa,
    }


def normalizar_mnist(recorte_bin: np.ndarray) -> np.ndarray | None:
    """Normaliza um recorte binário (traço branco em fundo preto) para o padrão MNIST 28x28.

    1) Recorta o menor retângulo envolvente não nulo.
    2) Redimensiona mantendo proporção para o maior lado ter 20 pixels.
    3) Posiciona no campo 28x28 centralizando pelo centro de massa.
    4) Normaliza intensidade para [0.0, 1.0] float32.
    """
    ys, xs = np.where(recorte_bin > 0)
    if len(ys) == 0:
        return None

    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = recorte_bin[y0:y1, x0:x1].astype("float32")
    h, w = crop.shape
    if h == 0 or w == 0:
        return None

    escala = 20.0 / max(h, w)
    novo_w = max(1, int(round(w * escala)))
    novo_h = max(1, int(round(h * escala)))
    interp = cv2.INTER_AREA if escala < 1.0 else cv2.INTER_LINEAR
    redim = cv2.resize(crop, (novo_w, novo_h), interpolation=interp)

    canvas = np.zeros((28, 28), dtype="float32")
    oy = (28 - novo_h) // 2
    ox = (28 - novo_w) // 2
    canvas[oy : oy + novo_h, ox : ox + novo_w] = redim

    soma = float(canvas.sum())
    if soma > 1e-6:
        cy, cx = ndimage.center_of_mass(canvas)
        shift_y = 13.5 - float(cy)
        shift_x = 13.5 - float(cx)
        # Limita deslocamento para evitar cortar extremidades longas
        shift_y = float(np.clip(shift_y, -4.0, 4.0))
        shift_x = float(np.clip(shift_x, -4.0, 4.0))
        canvas = ndimage.shift(canvas, shift=(shift_y, shift_x), order=1, mode="constant", cval=0.0)

    max_v = float(canvas.max())
    if max_v > 1.0:
        canvas = canvas / 255.0
    elif max_v > 1e-6 and max_v < 0.5:
        canvas = canvas / max_v

    return np.clip(canvas, 0.0, 1.0)[..., None].astype("float32")


def _filtrar_componentes(
    bin_img: np.ndarray, roi_w: int, roi_h: int
) -> list[tuple[int, int, int, int, int]]:
    """Extrai componentes conexos e filtra ruído, bordas e oclusões grandes."""
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(bin_img, connectivity=8)
    caixas: list[tuple[int, int, int, int, int]] = []

    area_max = 0.22 * roi_w * roi_h
    margem_borda = 2

    for idx in range(1, n_labels):
        x, y, w, h, area = [int(v) for v in stats[idx]]
        if area < MIN_COMP_AREA or area > area_max:
            continue
        if h < MIN_COMP_H or h > roi_h * MAX_COMP_H_RATIO:
            continue
        # Descarta componentes colados às bordas da ROI (braço, moldura do quadro)
        if x <= margem_borda or y <= margem_borda or (x + w) >= (roi_w - margem_borda) or (y + h) >= (roi_h - margem_borda):
            if w > roi_w * 0.25 or h > roi_h * 0.45:
                continue
        aspect = w / max(1, h)
        if aspect < MIN_ASPECT or aspect > MAX_ASPECT:
            continue
        densidade = area / max(1, w * h)
        if densidade < MIN_DENSIDADE or densidade > MAX_DENSIDADE:
            continue
        caixas.append((x, y, w, h, area))

    return caixas


def _juntar_fragmentos(
    caixas: list[tuple[int, int, int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Une fragmentos próximos pertencentes ao mesmo dígito (ex.: barra superior do 5)."""
    if len(caixas) <= 1:
        return [(x, y, w, h) for x, y, w, h, _ in caixas]

    caixas_ord = sorted(caixas, key=lambda c: c[0])
    usados = [False] * len(caixas_ord)
    unidas: list[tuple[int, int, int, int]] = []

    for i, (x1, y1, w1, h1, a1) in enumerate(caixas_ord):
        if usados[i]:
            continue
        rx0, ry0, rx1, ry1 = x1, y1, x1 + w1, y1 + h1
        usados[i] = True
        mudou = True
        while mudou:
            mudou = False
            rw = rx1 - rx0
            rh = ry1 - ry0
            for j, (x2, y2, w2, h2, a2) in enumerate(caixas_ord):
                if usados[j]:
                    continue
                bx0, by0, bx1, by1 = x2, y2, x2 + w2, y2 + h2
                # Sobreposição horizontal significativa + proximidade vertical
                inter_x = max(0, min(rx1, bx1) - max(rx0, bx0))
                min_w = max(1, min(rw, w2))
                gap_y = max(0, max(ry0, by0) - min(ry1, by1))
                gap_x = max(0, max(rx0, bx0) - min(rx1, bx1))
                ref_h = max(rh, h2)
                eh_frag_pequeno = min(h1, h2) < 0.45 * ref_h or min(a1, a2) < 0.35 * max(a1, a2)

                cond_vertical = (inter_x / min_w >= 0.35) and (gap_y <= MAX_FRAG_GAP_Y_RATIO * ref_h)
                cond_sobreposto = (inter_x > 0) and (gap_y <= 0.15 * ref_h) and eh_frag_pequeno
                cond_horiz_prox = eh_frag_pequeno and (gap_x <= MAX_FRAG_GAP_X_RATIO * min_w) and (gap_y <= 0.2 * ref_h)

                if cond_vertical or cond_sobreposto or cond_horiz_prox:
                    novo_w = max(rx1, bx1) - min(rx0, bx0)
                    novo_h = max(ry1, by1) - min(ry0, by0)
                    if (novo_w / max(1, novo_h)) <= MAX_ASPECT:
                        rx0, ry0 = min(rx0, bx0), min(ry0, by0)
                        rx1, ry1 = max(rx1, bx1), max(ry1, by1)
                        usados[j] = True
                        mudou = True
        unidas.append((rx0, ry0, rx1 - rx0, ry1 - ry0))

    return unidas


def _separar_encostados(
    bin_img: np.ndarray, caixas: list[tuple[int, int, int, int]]
) -> list[tuple[int, int, int, int]]:
    """Tenta separar dígitos largos encostados pelo vale mínimo da projeção vertical."""
    saida: list[tuple[int, int, int, int]] = []
    for x, y, w, h in caixas:
        if (w / max(1, h)) < SEPARAR_PROPORCAO_MIN or w < 24:
            saida.append((x, y, w, h))
            continue

        crop = bin_img[y : y + h, x : x + w]
        proj = (crop > 0).sum(axis=0).astype("float32")
        # Procura vale na faixa central [25%, 75%]
        i0 = max(2, int(0.25 * w))
        i1 = min(w - 2, int(0.75 * w))
        if i1 <= i0:
            saida.append((x, y, w, h))
            continue

        vale_rel = int(np.argmin(proj[i0:i1])) + i0
        vale_val = float(proj[vale_rel])
        pico_esq = float(proj[:vale_rel].max()) if vale_rel > 0 else 0.0
        pico_dir = float(proj[vale_rel + 1 :].max()) if vale_rel + 1 < w else 0.0
        pico_min = min(pico_esq, pico_dir)

        if pico_min > 0 and vale_val <= 0.25 * pico_min:
            if vale_rel >= 6:
                saida.append((x, y, vale_rel, h))
            if (w - vale_rel) >= 6:
                saida.append((x + vale_rel, y, w - vale_rel, h))
        else:
            saida.append((x, y, w, h))
    return saida


def _agrupar_linhas(caixas: list[tuple[int, int, int, int]]) -> list[tuple[int, int, int, int, int]]:
    """Agrupa caixas em linhas horizontais e ordena da esquerda para a direita."""
    if not caixas:
        return []

    hs = [h for _, _, _, h in caixas]
    tol_y = max(14.0, 0.55 * float(np.median(hs)))

    ordenadas_y = sorted(caixas, key=lambda c: c[1] + c[3] / 2.0)
    linhas: list[list[tuple[int, int, int, int]]] = []
    medias_y: list[float] = []

    for box in ordenadas_y:
        cy = box[1] + box[3] / 2.0
        if not linhas or abs(cy - medias_y[-1]) > tol_y:
            linhas.append([box])
            medias_y.append(cy)
        else:
            linhas[-1].append(box)
            medias_y[-1] = float(np.mean([b[1] + b[3] / 2.0 for b in linhas[-1]]))

    resultado: list[tuple[int, int, int, int, int]] = []
    for l_idx, grupo in enumerate(linhas):
        for x, y, w, h in sorted(grupo, key=lambda b: b[0]):
            resultado.append((x, y, w, h, l_idx))
    return resultado


def segmentar_quadro(
    frame_bgr: np.ndarray,
    roi_abs: tuple[int, int, int, int] | None = None,
    c_adapt: int = ADAPTIVE_C_PADRAO,
    usar_otsu: bool = False,
) -> tuple[list[DeteccaoSegmento], dict[str, np.ndarray], tuple[int, int, int, int]]:
    """Executa pré-processamento, segmentação e normalização MNIST sobre a ROI do quadro."""
    fh, fw = frame_bgr.shape[:2]
    if roi_abs is None:
        rx0, ry0, rx1, ry1 = 0, 0, fw, fh
    else:
        rx0, ry0, rx1, ry1 = roi_abs
        rx0 = max(0, min(fw - 1, rx0))
        ry0 = max(0, min(fh - 1, ry0))
        rx1 = max(rx0 + 1, min(fw, rx1))
        ry1 = max(ry0 + 1, min(fh, ry1))

    roi = frame_bgr[ry0:ry1, rx0:rx1]
    prep = preprocessar_quadro(roi, c_adapt=c_adapt, usar_otsu=usar_otsu)
    bin_img = prep["binaria"]
    rh, rw = bin_img.shape

    caixas_brutas = _filtrar_componentes(bin_img, rw, rh)
    caixas_unidas = _juntar_fragmentos(caixas_brutas)
    caixas_sep = _separar_encostados(bin_img, caixas_unidas)
    caixas_linhas = _agrupar_linhas(caixas_sep)

    deteccoes: list[DeteccaoSegmento] = []
    for x, y, w, h, l_idx in caixas_linhas:
        rec = bin_img[y : y + h, x : x + w]
        norm = normalizar_mnist(rec)
        if norm is None:
            continue
        deteccoes.append(
            DeteccaoSegmento(
                bbox=(rx0 + x, ry0 + y, w, h),
                recorte_28=norm,
                linha=l_idx,
            )
        )

    return deteccoes, prep, (rx0, ry0, rx1, ry1)
