"""Ciclo completo de processamento por quadro em tempo real (Seção 3.2 e 4.6)."""

from __future__ import annotations

import time
import cv2
import numpy as np

from src.config import (
    ADAPTIVE_C_PADRAO,
    LARGURA_PROC_MAX,
    LIMIAR_CHOW_CALIBRADO,
    ROI_PADRAO_REL,
)
from src.decisao import RastreadorDigitos, RastroDigito
from src.modelos import criar_preditor_rapido
from src.percepcao import DeteccaoSegmento, segmentar_quadro


def agrupar_leitura_linhas(rastros: list[RastroDigito]) -> list[str]:
    """Agrupa os rótulos decididos por linha em ordem esquerda -> direita."""
    if not rastros:
        return []
    ordenados = sorted(rastros, key=lambda r: (r.bbox[1] + r.bbox[3] / 2.0, r.bbox[0]))
    hs = [r.bbox[3] for r in ordenados]
    tol_y = max(14.0, 0.55 * float(np.median(hs)))

    grupos: list[list[RastroDigito]] = []
    medias_y: list[float] = []
    for r in ordenados:
        cy = r.bbox[1] + r.bbox[3] / 2.0
        if not grupos or abs(cy - medias_y[-1]) > tol_y:
            grupos.append([r])
            medias_y.append(cy)
        else:
            grupos[-1].append(r)
            medias_y[-1] = float(np.mean([g.bbox[1] + g.bbox[3] / 2.0 for g in grupos[-1]]))

    linhas_texto: list[str] = []
    for g in grupos[:3]:
        g_ord = sorted(g, key=lambda r: r.bbox[0])
        tokens = [str(r.classe_decidida) if r.classe_decidida is not None else "?" for r in g_ord]
        linhas_texto.append("".join(tokens))
    return linhas_texto


class PipelineTempoReal:
    """Executa Captura -> Percepção -> Reconhecimento -> Decisão -> Exibição com telemetria."""

    def __init__(
        self,
        modelo,
        limiar_chow: float = LIMIAR_CHOW_CALIBRADO,
        c_adapt: int = ADAPTIVE_C_PADRAO,
        roi_rel: tuple[float, float, float, float] = ROI_PADRAO_REL,
    ) -> None:
        self.predizer = criar_preditor_rapido(modelo)
        self.rastreador = RastreadorDigitos(limiar_chow=limiar_chow)
        self.c_adapt = c_adapt
        self.roi_rel = roi_rel
        self.debug_mode = False
        self.fps_suave = 0.0
        self.historico_latencias_ms: list[dict[str, float]] = []

    def _roi_absoluta(self, w: int, h: int) -> tuple[int, int, int, int]:
        x0, y0, x1, y1 = self.roi_rel
        return int(x0 * w), int(y0 * h), int(x1 * w), int(y1 * h)

    def processar_quadro(
        self, frame_bgr: np.ndarray, t_captura_ms: float = 0.0, desenhar: bool = True
    ) -> dict:
        """Processa um único quadro e retorna métricas, leituras e imagem anotada."""
        t_inicio = time.perf_counter()

        # Redimensiona quadro muito grande para garantir >= 10 FPS com folga
        h0, w0 = frame_bgr.shape[:2]
        if w0 > LARGURA_PROC_MAX:
            escala = LARGURA_PROC_MAX / float(w0)
            frame_proc = cv2.resize(
                frame_bgr,
                (LARGURA_PROC_MAX, int(round(h0 * escala))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            frame_proc = frame_bgr

        fh, fw = frame_proc.shape[:2]
        roi_abs = self._roi_absoluta(fw, fh)

        # Etapa 2: Percepção
        t_p0 = time.perf_counter()
        deteccoes, prep, roi_abs = segmentar_quadro(
            frame_proc, roi_abs=roi_abs, c_adapt=self.c_adapt
        )
        t_percepcao_ms = (time.perf_counter() - t_p0) * 1000.0

        # Etapa 3: Reconhecimento (um único lote para a CNN)
        t_r0 = time.perf_counter()
        if deteccoes:
            lote = np.stack([d.recorte_28 for d in deteccoes], axis=0)
            probs = self.predizer(lote)
        else:
            probs = np.empty((0, 10), dtype="float32")
        t_rec_ms = (time.perf_counter() - t_r0) * 1000.0

        # Etapa 4: Decisão (rastreamento IoU + fusão bayesiana + regra de Chow)
        t_d0 = time.perf_counter()
        rastros_visiveis = self.rastreador.atualizar(deteccoes, probs)
        linhas_lidas = agrupar_leitura_linhas(rastros_visiveis)
        t_decisao_ms = (time.perf_counter() - t_d0) * 1000.0

        # Etapa 5: Exibição
        t_e0 = time.perf_counter()
        canvas = frame_proc.copy() if desenhar else None
        total_sem_exib = (
            t_captura_ms + t_percepcao_ms + t_rec_ms + t_decisao_ms
        )
        fps_inst = 1000.0 / max(1.0, total_sem_exib)
        self.fps_suave = fps_inst if self.fps_suave == 0.0 else 0.8 * self.fps_suave + 0.2 * fps_inst

        if desenhar and canvas is not None:
            canvas = self._renderizar(
                canvas, roi_abs, rastros_visiveis, linhas_lidas, prep, deteccoes
            )
        t_exib_ms = (time.perf_counter() - t_e0) * 1000.0

        t_total_ms = t_captura_ms + (time.perf_counter() - t_inicio) * 1000.0
        lat = {
            "captura_ms": t_captura_ms,
            "percepcao_ms": t_percepcao_ms,
            "reconhecimento_ms": t_rec_ms,
            "decisao_ms": t_decisao_ms,
            "exibicao_ms": t_exib_ms,
            "total_ms": t_total_ms,
        }
        self.historico_latencias_ms.append(lat)

        return {
            "imagem": canvas,
            "rastros": rastros_visiveis,
            "linhas": linhas_lidas,
            "deteccoes": deteccoes,
            "prep": prep,
            "fps": self.fps_suave,
            "latencia": lat,
        }

    def _renderizar(
        self,
        canvas: np.ndarray,
        roi_abs: tuple[int, int, int, int],
        rastros: list[RastroDigito],
        linhas_lidas: list[str],
        prep: dict[str, np.ndarray],
        deteccoes: list[DeteccaoSegmento],
    ) -> np.ndarray:
        rx0, ry0, rx1, ry1 = roi_abs
        cv2.rectangle(canvas, (rx0, ry0), (rx1, ry1), (255, 180, 0), 2)

        for r in rastros:
            x, y, w, h = r.bbox
            if r.classe_decidida is None:
                cor = (0, 140, 255)
                texto = f"? ({r.confianca:.2f})"
            else:
                cor = (40, 200, 40)
                texto = f"{r.classe_decidida} ({r.confianca:.2f})"
            cv2.rectangle(canvas, (x, y), (x + w, y + h), cor, 2)
            ty = max(18, y - 6)
            cv2.putText(
                canvas, texto, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.58, cor, 2, cv2.LINE_AA
            )

        # Painel superior com FPS e leitura das linhas
        painel_h = 34 + 26 * max(1, len(linhas_lidas))
        overlay = canvas.copy()
        cv2.rectangle(overlay, (0, 0), (canvas.shape[1], painel_h), (20, 20, 20), -1)
        canvas = cv2.addWeighted(overlay, 0.65, canvas, 0.35, 0)

        cv2.putText(
            canvas,
            f"FPS: {self.fps_suave:.1f} | C={self.c_adapt} | [D]ebug [R]OI [Q]Sair",
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.60,
            (255, 255, 255),
            2,
            cv2.LINE_AA,
        )
        if linhas_lidas:
            for idx, txt in enumerate(linhas_lidas):
                cv2.putText(
                    canvas,
                    f"L{idx + 1}: {txt}",
                    (12, 52 + idx * 24),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.68,
                    (120, 255, 160),
                    2,
                    cv2.LINE_AA,
                )
        else:
            cv2.putText(
                canvas,
                "Leitura: (aguardando digitos)",
                (12, 52),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.60,
                (190, 190, 190),
                1,
                cv2.LINE_AA,
            )

        # Modo de depuração: mostra binarizada e recortes 28x28
        if self.debug_mode:
            bin_bgr = cv2.cvtColor(prep["binaria"], cv2.COLOR_GRAY2BGR)
            mini_w = 280
            mini_h = max(1, int(round(bin_bgr.shape[0] * (mini_w / bin_bgr.shape[1]))))
            mini_bin = cv2.resize(bin_bgr, (mini_w, mini_h))
            ch, cw = canvas.shape[:2]
            if mini_h + 70 < ch and mini_w + 10 < cw:
                canvas[ch - mini_h - 62 : ch - 62, cw - mini_w - 8 : cw - 8] = mini_bin
                cv2.rectangle(
                    canvas,
                    (cw - mini_w - 8, ch - mini_h - 62),
                    (cw - 8, ch - 62),
                    (0, 255, 255),
                    1,
                )

            # Faixa inferior com até 10 recortes 28x28 normalizados
            if deteccoes:
                tile = 48
                max_tiles = min(10, len(deteccoes), max(0, (cw - 16) // (tile + 4)))
                y_pos = ch - tile - 8
                if y_pos >= 0:
                    for k in range(max_tiles):
                        rec = (deteccoes[k].recorte_28[:, :, 0] * 255.0).astype("uint8")
                        rec_bgr = cv2.cvtColor(
                            cv2.resize(rec, (tile, tile), interpolation=cv2.INTER_NEAREST),
                            cv2.COLOR_GRAY2BGR,
                        )
                        x_pos = 8 + k * (tile + 4)
                        canvas[y_pos : y_pos + tile, x_pos : x_pos + tile] = rec_bgr
                        cv2.rectangle(
                            canvas, (x_pos, y_pos), (x_pos + tile, y_pos + tile), (0, 255, 255), 1
                        )

        return canvas
