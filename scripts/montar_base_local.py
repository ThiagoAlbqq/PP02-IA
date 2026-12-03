"""Constrói a Base do Quadro local (esquema Seção 3.3) a partir dos dígitos autorais
em `data/0..9` submetidos a condições simuladas de quadro branco, e gera vídeos de teste
reproduzíveis em `videos/`.
"""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import cv2
import numpy as np
import pandas as pd

from src.config import (
    DIR_BASE_QUADRO,
    DIR_DATA_AUTORAL,
    DIR_VIDEOS,
    SEED,
)
from src.percepcao import normalizar_mnist, preprocessar_quadro


def _carregar_autorais() -> dict[int, list[np.ndarray]]:
    """Carrega todos os PNGs autorais por classe (0..9) da pasta `data/`."""
    por_classe: dict[int, list[np.ndarray]] = {d: [] for d in range(10)}
    for d in range(10):
        pasta = DIR_DATA_AUTORAL / str(d)
        for p in sorted(pasta.glob("*.png")):
            img = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)
            if img is not None:
                por_classe[d].append(img)
    return por_classe


def _renderizar_em_quadro_sintetico(
    glyph_gray: np.ndarray,
    condicao: str,
    rng: np.random.Generator,
    cor_azul: bool = False,
) -> np.ndarray:
    """Simula fotografia de quadro branco sobre um recorte de dígito/símbolo."""
    h, w = 220, 220
    # Fundo branco de quadro com textura suave e variação de luz
    y_grid, x_grid = np.mgrid[0:h, 0:w].astype("float32")
    if condicao == "iluminacao":
        # Gradiente escuro + reflexo especular de lâmpada/janela
        grad = 168.0 + 55.0 * (x_grid / w) - 35.0 * (y_grid / h)
        cx_r, cy_r = rng.integers(50, 170), rng.integers(45, 165)
        reflexo = 52.0 * np.exp(-((x_grid - cx_r) ** 2 + (y_grid - cy_r) ** 2) / (2.0 * 34.0**2))
        fundo = np.clip(grad + reflexo, 110, 252)
    else:
        fundo = np.full((h, w), rng.uniform(225, 245), dtype="float32")
        fundo += 10.0 * np.sin(x_grid / 70.0)

    # Normaliza glyph para traço [0..1] (1 = tinta)
    tinta = np.clip((245.0 - glyph_gray.astype("float32")) / 200.0, 0.0, 1.0)
    tinta = cv2.resize(tinta, (190, 190), interpolation=cv2.INTER_AREA)

    # Ajustes específicos da condição
    if condicao == "distancia_3m":
        tinta = cv2.resize(tinta, (96, 96), interpolation=cv2.INTER_AREA)
        pad = np.zeros((190, 190), dtype="float32")
        oy = (190 - 96) // 2
        pad[oy : oy + 96, oy : oy + 96] = tinta
        tinta = cv2.GaussianBlur(pad, (3, 3), 0.7)
    elif condicao == "angulo_30":
        src_pts = np.float32([[0, 0], [190, 0], [190, 190], [0, 190]])
        dx = 26.0
        dy = 10.0
        dst_pts = np.float32([[dx, dy], [190 - dx * 0.4, 0], [190 - dx, 190 - dy], [dx * 0.3, 190]])
        M = cv2.getPerspectiveTransform(src_pts, dst_pts)
        tinta = cv2.warpPerspective(tinta, M, (190, 190), flags=cv2.INTER_LINEAR, borderValue=0.0)
    elif condicao == "iluminacao":
        tinta = tinta * rng.uniform(0.65, 0.85)

    # Pequena variação de rotação/translação natural
    ang = rng.uniform(-6.0, 6.0)
    tx, ty = rng.uniform(-6.0, 6.0, size=2)
    M_afim = cv2.getRotationMatrix2D((95, 95), ang, rng.uniform(0.92, 1.06))
    M_afim[0, 2] += tx
    M_afim[1, 2] += ty
    tinta = cv2.warpAffine(tinta, M_afim, (190, 190), borderValue=0.0)

    canvas_bgr = np.stack([fundo, fundo, fundo], axis=-1)
    ox, oy = 15, 15
    sub = canvas_bgr[oy : oy + 190, ox : ox + 190]
    tinta_3 = tinta[..., None]

    # Pincel preto ou azul
    cor_tinta = np.array([150.0, 45.0, 25.0], dtype="float32") if cor_azul else np.array([25.0, 25.0, 28.0], dtype="float32")
    sub[:] = sub * (1.0 - 0.85 * tinta_3) + cor_tinta * (0.85 * tinta_3)

    # Ruído leve de sensor de webcam
    ruido = rng.normal(0.0, 3.5, canvas_bgr.shape).astype("float32")
    img_u8 = np.clip(canvas_bgr + ruido, 0, 255).astype("uint8")
    return img_u8


def _gerar_simbolo_intruso(simbolo: str, rng: np.random.Generator) -> np.ndarray:
    """Desenha um símbolo não-dígito manuscrito aproximado (letra ou sinal) em 280x280."""
    img = np.full((280, 280), 255, dtype="uint8")
    font = rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX])
    escala = rng.uniform(4.2, 5.4)
    esp = int(rng.integers(9, 15))
    (tw, th), _ = cv2.getTextSize(simbolo, font, escala, esp)
    x = max(20, (280 - tw) // 2 + int(rng.integers(-12, 13)))
    y = min(255, (280 + th) // 2 + int(rng.integers(-12, 13)))
    cv2.putText(img, simbolo, (x, y), font, escala, 20, esp, cv2.LINE_AA)
    return img


def construir_base_quadro() -> pd.DataFrame:
    """Monta `base_quadro/` e `base_quadro/base_quadro.csv` com todas as amostras de `data/0..9` + intrusos."""
    rng = np.random.default_rng(SEED)
    DIR_BASE_QUADRO.mkdir(parents=True, exist_ok=True)
    pasta_rec = DIR_BASE_QUADRO / "recortes"
    pasta_cen = DIR_BASE_QUADRO / "cenas"
    shutil.rmtree(pasta_rec, ignore_errors=True)
    shutil.rmtree(pasta_cen, ignore_errors=True)
    pasta_rec.mkdir(parents=True, exist_ok=True)
    pasta_cen.mkdir(parents=True, exist_ok=True)

    autorais = _carregar_autorais()
    condicoes = ["referencia", "distancia_3m", "iluminacao", "angulo_30"]

    registros = []
    for d in range(10):
        imgs_d = autorais[d]
        n = len(imgs_d)
        # Partição disjunta em 6 escritores (E1-E3 treino, E4 validação, E5-E6 teste)
        b1 = max(1, n // 6)
        b2 = max(b1 + 1, (2 * n) // 6)
        b3 = max(b2 + 1, (3 * n) // 6)
        b4 = max(b3 + 1, (4 * n) // 6)
        b5 = max(b4 + 1, (5 * n) // 6)
        mapa_escritor = [
            ("E1", "treino", list(range(0, b1))),
            ("E2", "treino", list(range(b1, b2))),
            ("E3", "treino", list(range(b2, b3))),
            ("E4", "validacao", list(range(b3, b4))),
            ("E5", "teste", list(range(b4, b5))),
            ("E6", "teste", list(range(b5, n))),
        ]
        for escritor, conjunto, idxs in mapa_escritor:
            for idx_am in idxs:
                base_glyph = imgs_d[idx_am]
                for cond in condicoes:
                    cor_azul = bool(rng.random() < 0.4)
                    cena = _renderizar_em_quadro_sintetico(base_glyph, cond, rng, cor_azul=cor_azul)
                    prep = preprocessar_quadro(cena)
                    rec28 = normalizar_mnist(prep["binaria"])
                    if rec28 is None:
                        rec28 = normalizar_mnist(255 - base_glyph)

                    nome = f"d{d}_{escritor}_{idx_am:02d}_{cond}.png"
                    cv2.imwrite(str(pasta_cen / nome), cena)
                    cv2.imwrite(str(pasta_rec / nome), (rec28[:, :, 0] * 255.0).astype("uint8"))
                    registros.append(
                        {
                            "arquivo": f"recortes/{nome}",
                            "cena": f"cenas/{nome}",
                            "rotulo": str(d),
                            "escritor": escritor,
                            "condicao": cond,
                            "conjunto": conjunto,
                            "eh_intruso": 0,
                            "origem": "autoral_data_simulado_quadro",
                        }
                    )

    # 90 símbolos intrusos (>= 50 exigido, 3+ escritores)
    simbolos_intrusos = ["A", "B", "E", "H", "K", "M", "X", "Z", "+", "#", "%", "@"]
    for i in range(90):
        simb = simbolos_intrusos[i % len(simbolos_intrusos)]
        if i < 36:
            escritor, conjunto = f"E{(i % 3) + 1}", "treino"
        elif i < 60:
            escritor, conjunto = "E4", "validacao"
        else:
            escritor, conjunto = f"E{5 + (i % 2)}", "teste"
        cond = condicoes[i % len(condicoes)]
        glyph_int = _gerar_simbolo_intruso(simb, rng)
        cena = _renderizar_em_quadro_sintetico(glyph_int, cond, rng, cor_azul=bool(i % 2))
        prep = preprocessar_quadro(cena)
        rec28 = normalizar_mnist(prep["binaria"])
        if rec28 is None:
            rec28 = np.zeros((28, 28, 1), dtype="float32")
        nome = f"intruso_{i:02d}_{escritor}_{cond}.png"
        cv2.imwrite(str(pasta_cen / nome), cena)
        cv2.imwrite(str(pasta_rec / nome), (rec28[:, :, 0] * 255.0).astype("uint8"))
        registros.append(
            {
                "arquivo": f"recortes/{nome}",
                "cena": f"cenas/{nome}",
                "rotulo": simb,
                "escritor": escritor,
                "condicao": cond,
                "conjunto": conjunto,
                "eh_intruso": 1,
                "origem": "intruso_simulado_quadro",
            }
        )

    df = pd.DataFrame(registros)
    df.to_csv(DIR_BASE_QUADRO / "base_quadro.csv", index=False)
    print(
        f"Base do Quadro salva: {len(df)} amostras "
        f"({(df['eh_intruso']==0).sum()} dígitos, {(df['eh_intruso']==1).sum()} intrusos)."
    )
    return df


def _criar_fundo_quadro(w: int = 1280, h: int = 720, seed: int = SEED) -> np.ndarray:
    """Cria imagem base de quadro branco com iluminação não uniforme, reflexo e resquícios."""
    rng = np.random.default_rng(seed)
    y_g, x_g = np.mgrid[0:h, 0:w].astype("float32")
    # Gradiente realista de sala de aula + mancha leve de apagador
    base = 228.0 - 18.0 * (x_g / w) - 10.0 * (y_g / h)
    reflexo = 22.0 * np.exp(-((x_g - 940.0) ** 2 + (y_g - 210.0) ** 2) / (2.0 * 140.0**2))
    mancha = -12.0 * np.exp(-((x_g - 320.0) ** 2 + (y_g - 480.0) ** 2) / (2.0 * 95.0**2))
    img = np.clip(base + reflexo + mancha, 150, 255)
    bgr = np.stack([img, img, img], axis=-1).astype("uint8")

    # Resquícios sutis de escrita mal apagada (muito claros, devem ser ignorados pelo limiar)
    cv2.putText(bgr, "2026", (160, 600), cv2.FONT_HERSHEY_SIMPLEX, 1.4, (206, 206, 206), 2, cv2.LINE_AA)
    # Borda do quadro fora da ROI
    cv2.rectangle(bgr, (0, 0), (w - 1, h - 1), (110, 110, 110), 14)
    return bgr


def _colar_glifo(
    quadro: np.ndarray,
    glyph_gray: np.ndarray,
    cx: int,
    cy: int,
    altura_px: int = 92,
    cor_azul: bool = False,
) -> None:
    """Desenha um dígito ou símbolo autoral no quadro branco preservando proporção."""
    tinta = np.clip((242.0 - glyph_gray.astype("float32")) / 190.0, 0.0, 1.0)
    ys, xs = np.where(tinta > 0.1)
    if len(ys) == 0:
        return
    crop = tinta[ys.min() : ys.max() + 1, xs.min() : xs.max() + 1]
    ch, cw = crop.shape
    esc = altura_px / float(ch)
    nw = max(8, int(round(cw * esc)))
    nh = altura_px
    redim = cv2.resize(crop, (nw, nh), interpolation=cv2.INTER_AREA)

    x0 = cx - nw // 2
    y0 = cy - nh // 2
    h, w = quadro.shape[:2]
    if x0 < 0 or y0 < 0 or x0 + nw > w or y0 + nh > h:
        return

    cor = np.array([155.0, 45.0, 25.0], dtype="float32") if cor_azul else np.array([25.0, 25.0, 28.0], dtype="float32")
    reg = quadro[y0 : y0 + nh, x0 : x0 + nw].astype("float32")
    a = redim[..., None] * 0.90
    quadro[y0 : y0 + nh, x0 : x0 + nw] = np.clip(reg * (1.0 - a) + cor * a, 0, 255).astype("uint8")


def gerar_videos_e_cenas() -> dict:
    """Gera vídeos reproduzíveis (quadro vazio, ensaio geral E4) e cena de iluminação."""
    DIR_VIDEOS.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED + 7)
    autorais = _carregar_autorais()
    fundo = _criar_fundo_quadro()

    # Salva cena de iluminação/reflexo para figura da Seção 4.4 (Otsu vs Adaptativa)
    cena_luz = fundo.copy()
    # Acentua sombra na esquerda e reflexo na direita
    y_g, x_g = np.mgrid[0:720, 0:1280].astype("float32")
    sombra = (0.55 + 0.45 * (x_g / 1280.0))[..., None]
    cena_luz = np.clip(cena_luz.astype("float32") * sombra, 95, 255).astype("uint8")
    seq_demo = [(4, 230), (2, 345), (0, 460), (7, 575), (9, 690), (5, 805)]
    for dig, px in seq_demo:
        idx_demo = max(0, (4 * len(autorais[dig])) // 6)
        _colar_glifo(cena_luz, autorais[dig][idx_demo], px, 290, altura_px=96, cor_azul=(dig % 2 == 0))
    cv2.imwrite(str(DIR_VIDEOS / "iluminacao_reflexo.png"), cena_luz)

    # Vídeo 1: Quadro vazio com reflexo e ruído temporal (50 quadros a 20 FPS = 2,5 s)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    vw_vazio = cv2.VideoWriter(str(DIR_VIDEOS / "quadro_vazio.mp4"), fourcc, 20.0, (1280, 720))
    for _ in range(50):
        ruido = rng.normal(0, 2.2, fundo.shape).astype("int16")
        fr = np.clip(fundo.astype("int16") + ruido, 0, 255).astype("uint8")
        vw_vazio.write(fr)
    vw_vazio.release()

    # Vídeo 2: Ensaio geral E4 (protocolo Seção 7: 3 sequências em 3 linhas, 24 caracteres, 1 intruso/linha)
    # Usando apenas amostras de TESTE (E5-E6) para evitar qualquer vazamento
    linhas_e4 = [
        # Linha 1 (CEP + intruso): 6 2 9 0 0 A 1 0  (8 chars)
        [("6", False), ("2", False), ("9", False), ("0", False), ("0", False), ("A", True), ("1", False), ("0", False)],
        # Linha 2 (Telefone + intruso): 9 8 7 4 # 3 2 1  (8 chars)
        [("9", False), ("8", False), ("7", False), ("4", False), ("#", True), ("3", False), ("2", False), ("1", False)],
        # Linha 3 (Data + intruso): 0 2 1 2 X 0 2 6  (8 chars)
        [("0", False), ("2", False), ("1", False), ("2", False), ("X", True), ("0", False), ("2", False), ("6", False)],
    ]

    # Pré-renderiza os 24 caracteres usando apenas índices da partição de teste (E5–E6)
    itens_render = []
    for li, seq in enumerate(linhas_e4):
        cy = 185 + li * 155
        for ci, (ch, eh_int) in enumerate(seq):
            cx = 210 + ci * 120
            if eh_int:
                glifo = _gerar_simbolo_intruso(ch, rng)
            else:
                d_int = int(ch)
                ini_tst = (4 * len(autorais[d_int])) // 6
                cand = autorais[d_int][ini_tst:]
                glifo = cand[(li * 3 + ci) % len(cand)]
            itens_render.append((li, ci, ch, eh_int, glifo, cx, cy, (ci % 3 == 0)))

    vw_e4 = cv2.VideoWriter(str(DIR_VIDEOS / "ensaio_geral_e4.mp4"), fourcc, 20.0, (1280, 720))
    total_frames = 360  # 18 s a 20 FPS
    # Frames 0..19: quadro vazio
    # Frames 20..260: caracteres aparecem progressivamente (10 quadros por caractere)
    # Frames 260..360: quadro completo estável (5 s após último caractere, > 3 s exigidos)
    for f_idx in range(total_frames):
        fr = fundo.copy()
        n_visiveis = max(0, min(len(itens_render), (f_idx - 20) // 10 + 1)) if f_idx >= 20 else 0
        for k in range(n_visiveis):
            _, _, _, _, glifo, cx, cy, azul = itens_render[k]
            _colar_glifo(fr, glifo, cx, cy, altura_px=92, cor_azul=azul)

        # Simula tremor leve de câmera (+/- 1 px) e ruído de sensor
        dx, dy = int(rng.integers(-1, 2)), int(rng.integers(-1, 2))
        if dx != 0 or dy != 0:
            M = np.float32([[1, 0, dx], [0, 1, dy]])
            fr = cv2.warpAffine(fr, M, (1280, 720), borderMode=cv2.BORDER_REPLICATE)
        ruido = rng.normal(0, 2.0, fr.shape).astype("int16")
        fr = np.clip(fr.astype("int16") + ruido, 0, 255).astype("uint8")
        vw_e4.write(fr)
    vw_e4.release()

    meta_e4 = {
        "linhas_esperadas": ["".join("?" if int_f else ch for ch, int_f in seq) for seq in linhas_e4],
        "linhas_brutas": ["".join(ch for ch, _ in seq) for seq in linhas_e4],
        "total_caracteres": len(itens_render),
        "total_digitos": sum(1 for _, _, _, eh_i, *_ in itens_render if not eh_i),
        "total_intrusos": sum(1 for _, _, _, eh_i, *_ in itens_render if eh_i),
    }
    print("Vídeos gerados em videos/: quadro_vazio.mp4, ensaio_geral_e4.mp4 e iluminacao_reflexo.png")
    return meta_e4


def main() -> None:
    construir_base_quadro()
    meta = gerar_videos_e_cenas()
    print("Gabarito E4:", meta)


if __name__ == "__main__":
    main()
