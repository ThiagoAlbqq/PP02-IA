"""Aplicação em tempo real (Modalidade A): câmera ao vivo ou vídeo gravado com um único comando."""

from __future__ import annotations

import argparse
import os
import sys
import time

import cv2

from src.config import ADAPTIVE_C_PADRAO, DIR_MODELOS, LIMIAR_CHOW_CALIBRADO, ROI_PADRAO_REL
from src.modelos import carregar_modelo
from src.pipeline import PipelineTempoReal


def selecionar_roi_interativa(frame) -> tuple[float, float, float, float] | None:
    box = cv2.selectROI("Selecionar ROI do Quadro", frame, fromCenter=False, showCrosshair=True)
    cv2.destroyWindow("Selecionar ROI do Quadro")
    x, y, w, h = [int(v) for v in box]
    if w < 40 or h < 40:
        return None
    fh, fw = frame.shape[:2]
    return (x / fw, y / fh, (x + w) / fw, (y + h) / fh)


def listar_cameras(max_idx: int = 6) -> None:
    print("Verificando câmeras disponíveis (índices 0 a 5):")
    encontradas = 0
    for idx in range(max_idx):
        cap = cv2.VideoCapture(idx)
        if cap.isOpened():
            ok, fr = cap.read()
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            status = f"{w}x{h}" if ok and fr is not None else "aberta (sem frame inicial)"
            print(f"  --camera {idx}: disponível ({status})")
            encontradas += 1
            cap.release()
    if encontradas == 0:
        print("  Nenhuma câmera detectada.")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="PP02 - Reconhecimento de Dígitos Manuscritos em Tempo Real (Modalidade A)"
    )
    parser.add_argument("--camera", type=int, default=0, help="Índice da webcam / OBS Virtual Camera (padrão: 0)")
    parser.add_argument("--listar-cameras", action="store_true", help="Lista índices de câmeras disponíveis e sai")
    parser.add_argument("--video", type=str, default=None, help="Caminho para vídeo gravado (opcional)")
    parser.add_argument(
        "--modelo",
        type=str,
        default=str(DIR_MODELOS / "cnn_equipe_mnist.pt"),
        help="Caminho do modelo .pt treinado",
    )
    parser.add_argument(
        "--limiar",
        type=float,
        default=LIMIAR_CHOW_CALIBRADO,
        help="Limiar da regra de rejeição de Chow",
    )
    parser.add_argument(
        "--c-adapt",
        type=int,
        default=ADAPTIVE_C_PADRAO,
        help="Constante C da limiarização adaptativa",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Inicia com o modo de depuração ativado (binarizada + recortes 28x28)",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Executa sem janela GUI (útil para testes automatizados em vídeo gravado)",
    )
    parser.add_argument(
        "--max-quadros",
        type=int,
        default=0,
        help="Limita número de quadros processados (0 = todos)",
    )
    args = parser.parse_args()

    if args.listar_cameras:
        listar_cameras()
        return 0

    if not os.path.isfile(args.modelo):
        print(f"Erro: modelo não encontrado em {args.modelo}. Execute `python run_treino.py` primeiro.", file=sys.stderr)
        return 1

    modelo = carregar_modelo(args.modelo)
    pipeline = PipelineTempoReal(
        modelo=modelo,
        limiar_chow=args.limiar,
        c_adapt=args.c_adapt,
        roi_rel=ROI_PADRAO_REL,
    )
    pipeline.debug_mode = args.debug

    fonte = args.video if args.video else args.camera
    cap = cv2.VideoCapture(fonte)
    if not cap.isOpened():
        print(f"Erro: não foi possível abrir a fonte de vídeo: {fonte}", file=sys.stderr)
        return 1

    if not args.video:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    quadros = 0
    total_anuncios = 0
    ultima_leitura: list[str] = []

    try:
        while True:
            tc0 = time.perf_counter()
            ok, frame = cap.read()
            t_cap_ms = (time.perf_counter() - tc0) * 1000.0
            if not ok:
                break

            res = pipeline.processar_quadro(frame, t_captura_ms=t_cap_ms, desenhar=not args.headless)
            quadros += 1
            total_anuncios += len(res["rastros"])
            if res["linhas"]:
                ultima_leitura = res["linhas"]

            if not args.headless:
                cv2.imshow("PP02 - Reconhecimento de Digitos em Tempo Real", res["imagem"])
                tecla = cv2.waitKey(1) & 0xFF
                if tecla in (ord("q"), 27):
                    break
                elif tecla == ord("d"):
                    pipeline.debug_mode = not pipeline.debug_mode
                elif tecla == ord("r"):
                    nova_roi = selecionar_roi_interativa(res["imagem"])
                    if nova_roi is not None:
                        pipeline.roi_rel = nova_roi
                        pipeline.rastreador.reset()
                elif tecla in (ord("+"), ord("=")):
                    pipeline.c_adapt = min(35, pipeline.c_adapt + 1)
                elif tecla == ord("-"):
                    pipeline.c_adapt = max(2, pipeline.c_adapt - 1)

            if args.max_quadros > 0 and quadros >= args.max_quadros:
                break
    finally:
        cap.release()
        if not args.headless:
            cv2.destroyAllWindows()

    lats = pipeline.historico_latencias_ms
    fps_medio = 1000.0 / max(1e-6, sum(x["total_ms"] for x in lats) / max(1, len(lats)))
    print(f"Quadros processados: {quadros}")
    print(f"FPS médio: {fps_medio:.2f}")
    print(f"Total de detecções anunciadas (soma por quadro): {total_anuncios}")
    print(f"Última leitura estável: {ultima_leitura}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
