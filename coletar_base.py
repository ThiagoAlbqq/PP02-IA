"""Ferramenta de coleta rápida da Base do Quadro (dica pág. 4 do PP02):
Cada pessoa escreve '0 1 2 3 4 5 6 7 8 9' em ordem no quadro; o script segmenta,
ordena da esquerda para a direita, pré-atribui os rótulos 0..9 e salva recortes + CSV após conferência.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import cv2
import pandas as pd

from src.config import ADAPTIVE_C_PADRAO, CSV_BASE_QUADRO, DIR_BASE_QUADRO, ROI_PADRAO_REL
from src.percepcao import segmentar_quadro


def coletar_de_imagem(
    img_bgr,
    escritor: str,
    condicao: str,
    conjunto: str,
    eh_intruso: bool = False,
    rotulo_fixo: str | None = None,
    c_adapt: int = ADAPTIVE_C_PADRAO,
    auto_confirmar: bool = False,
) -> int:
    DIR_BASE_QUADRO.mkdir(parents=True, exist_ok=True)
    pasta_recortes = DIR_BASE_QUADRO / "recortes"
    pasta_recortes.mkdir(parents=True, exist_ok=True)

    fh, fw = img_bgr.shape[:2]
    x0, y0, x1, y1 = ROI_PADRAO_REL
    roi_abs = (int(x0 * fw), int(y0 * fh), int(x1 * fw), int(y1 * fh))
    deteccoes, _, _ = segmentar_quadro(img_bgr, roi_abs=roi_abs, c_adapt=c_adapt)

    if not deteccoes:
        print("Nenhum candidato segmentado na imagem.")
        return 0

    novos = []
    existentes = pd.read_csv(CSV_BASE_QUADRO) if CSV_BASE_QUADRO.exists() else pd.DataFrame()
    prox_idx = len(existentes) + 1

    for i, det in enumerate(deteccoes):
        sugestao = rotulo_fixo if rotulo_fixo is not None else str(i % 10)
        if auto_confirmar:
            rot = sugestao
        else:
            rec_vis = cv2.resize((det.recorte_28[:, :, 0] * 255).astype("uint8"), (140, 140), interpolation=cv2.INTER_NEAREST)
            cv2.imshow(f"Conferir recorte #{i} (sugestao={sugestao})", rec_vis)
            cv2.waitKey(1)
            resp = input(f"Recorte #{i}: confirmar '{sugestao}' (Enter), digitar novo rótulo ou 'x' para descartar: ").strip()
            cv2.destroyAllWindows()
            if resp.lower() == "x":
                continue
            rot = resp if resp else sugestao

        nome_arq = f"{escritor}_{condicao}_{prox_idx:04d}.png"
        prox_idx += 1
        caminho = pasta_recortes / nome_arq
        cv2.imwrite(str(caminho), (det.recorte_28[:, :, 0] * 255.0).astype("uint8"))
        novos.append(
            {
                "arquivo": f"recortes/{nome_arq}",
                "rotulo": rot,
                "escritor": escritor,
                "condicao": condicao,
                "conjunto": conjunto,
                "eh_intruso": int(eh_intruso),
            }
        )

    if novos:
        df_novo = pd.DataFrame(novos)
        df_final = pd.concat([existentes, df_novo], ignore_index=True) if len(existentes) else df_novo
        df_final.to_csv(CSV_BASE_QUADRO, index=False)
        print(f"Salvos {len(novos)} recortes em {CSV_BASE_QUADRO}.")
    return len(novos)


def main() -> int:
    parser = argparse.ArgumentParser(description="Coleta guiada da Base do Quadro (Seção 3.3)")
    parser.add_argument("--escritor", required=True, help="Código do escritor (ex: E1, E2...)")
    parser.add_argument(
        "--condicao",
        required=True,
        choices=["referencia", "distancia_3m", "iluminacao", "angulo_30"],
        help="Condição de captura",
    )
    parser.add_argument(
        "--conjunto",
        required=True,
        choices=["treino", "validacao", "teste"],
        help="Partição por escritor",
    )
    parser.add_argument("--imagem", type=str, default=None, help="Foto do quadro (se omitido, usa webcam)")
    parser.add_argument("--intruso", action="store_true", help="Marca os recortes como símbolos não-dígitos")
    parser.add_argument("--rotulo", type=str, default=None, help="Rótulo fixo (útil para intrusos)")
    parser.add_argument("--auto", action="store_true", help="Confirma automaticamente a ordenação 0..9")
    args = parser.parse_args()

    if args.imagem:
        img = cv2.imread(args.imagem)
        if img is None:
            print(f"Erro ao ler imagem: {args.imagem}")
            return 1
    else:
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            print("Erro: webcam indisponível.")
            return 1
        print("Posicione o quadro com '0 1 2 3 4 5 6 7 8 9'. Pressione ESPAÇO para capturar ou Q para sair.")
        img = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow("Coleta Base do Quadro - [ESPACO] Capturar | [Q] Sair", frame)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                img = frame.copy()
                break
            elif k in (ord("q"), 27):
                break
        cap.release()
        cv2.destroyAllWindows()
        if img is None:
            return 0

    coletar_de_imagem(
        img,
        escritor=args.escritor,
        condicao=args.condicao,
        conjunto=args.conjunto,
        eh_intruso=args.intruso,
        rotulo_fixo=args.rotulo,
        auto_confirmar=args.auto,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
