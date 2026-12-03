"""Incerteza e teoria da decisão: rastreamento IoU, fusão temporal bayesiana e regra de Chow."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import numpy as np

from src.config import (
    DIST_CENTROID_MAX_NORM,
    IOU_LIMIAR,
    JANELA_K,
    LAMBDA_E,
    LAMBDA_R,
    LIMIAR_CHOW_CALIBRADO,
    MAX_AUSENTE_QUADROS,
    MIN_HITS_ANUNCIO,
    TAU_TEMPERATURA,
)
from src.percepcao import DeteccaoSegmento


def calcular_iou(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    """Calcula Intersection over Union entre duas caixas (x, y, w, h)."""
    x1, y1, w1, h1 = b1
    x2, y2, w2, h2 = b2
    ix0 = max(x1, x2)
    iy0 = max(y1, y2)
    ix1 = min(x1 + w1, x2 + w2)
    iy1 = min(y1 + h1, y2 + h2)
    iw = max(0, ix1 - ix0)
    ih = max(0, iy1 - iy0)
    inter = iw * ih
    if inter == 0:
        return 0.0
    uniao = w1 * h1 + w2 * h2 - inter
    return inter / max(1.0, float(uniao))


def _dist_centroide_norm(b1: tuple[int, int, int, int], b2: tuple[int, int, int, int]) -> float:
    c1x, c1y = b1[0] + b1[2] / 2.0, b1[1] + b1[3] / 2.0
    c2x, c2y = b2[0] + b2[2] / 2.0, b2[1] + b2[3] / 2.0
    escala = max(1.0, (b1[3] + b2[3]) / 2.0)
    return float(np.hypot(c1x - c2x, c1y - c2y) / escala)


def fusao_bayesiana(probs_seq: np.ndarray, tau: float = TAU_TEMPERATURA) -> np.ndarray:
    """Fusão bayesiana ingênua com classes equiprováveis e atenuação de temperatura `tau`.

    P(c | x_{1:k}) proporcional a prod_t P(c | x_t)^(1/tau) = exp(1/tau * sum_t log P(c | x_t)).
    `tau >= 1` mitiga a violação da independência condicional entre quadros consecutivos.
    """
    eps = 1e-7
    p = np.clip(np.asarray(probs_seq, dtype="float64"), eps, 1.0)
    log_soma = np.sum(np.log(p) / max(1e-6, tau), axis=0)
    log_soma -= np.max(log_soma)
    post = np.exp(log_soma)
    return (post / np.sum(post)).astype("float64")


def fusao_media(probs_seq: np.ndarray) -> np.ndarray:
    """Média aritmética das probabilidades a posteriori dos últimos k quadros."""
    p = np.asarray(probs_seq, dtype="float64")
    media = np.mean(p, axis=0)
    return media / max(1e-9, float(np.sum(media)))


def fusao_voto(probs_seq: np.ndarray) -> np.ndarray:
    """Voto majoritário dos últimos k quadros convertido em distribuição de frequência."""
    votos = np.argmax(probs_seq, axis=1)
    cont = np.bincount(votos, minlength=10).astype("float64")
    return cont / max(1.0, float(np.sum(cont)))


def decidir_chow(
    posterior: np.ndarray,
    limiar: float = LIMIAR_CHOW_CALIBRADO,
    lambda_r: float = LAMBDA_R,
    lambda_e: float = LAMBDA_E,
) -> tuple[int | None, float, float]:
    """Regra de decisão ótima de Chow (1970).

    Limiar teórico = 1 - lambda_r / lambda_e.
    Retorna (classe_ou_None, confianca_max, custo_esperado_decisao).
    """
    c_star = int(np.argmax(posterior))
    conf = float(posterior[c_star])
    custo_anunciar = lambda_e * (1.0 - conf)
    if conf >= limiar:
        return c_star, conf, custo_anunciar
    return None, conf, lambda_r


@dataclass
class RastroDigito:
    """Estado temporal de um dígito rastreado entre quadros."""

    track_id: int
    bbox: tuple[int, int, int, int]
    linha: int
    historico_probs: deque = field(default_factory=lambda: deque(maxlen=JANELA_K))
    hits: int = 1
    ausente: int = 0
    classe_decidida: int | None = None
    confianca: float = 0.0

    def atualizar(
        self,
        bbox: tuple[int, int, int, int],
        linha: int,
        probs: np.ndarray,
        limiar_chow: float,
        tau: float,
    ) -> None:
        self.bbox = bbox
        self.linha = linha
        self.historico_probs.append(np.asarray(probs, dtype="float32"))
        self.hits += 1
        self.ausente = 0

        seq = np.stack(list(self.historico_probs), axis=0)
        post = fusao_bayesiana(seq, tau=tau)
        cls, conf, _ = decidir_chow(post, limiar=limiar_chow)
        self.classe_decidida = cls
        self.confianca = conf


class RastreadorDigitos:
    """Associa detecções por IoU, gerencia rastros e aplica fusão bayesiana + regra de Chow."""

    def __init__(
        self,
        janela_k: int = JANELA_K,
        iou_limiar: float = IOU_LIMIAR,
        min_hits: int = MIN_HITS_ANUNCIO,
        max_ausente: int = MAX_AUSENTE_QUADROS,
        limiar_chow: float = LIMIAR_CHOW_CALIBRADO,
        tau: float = TAU_TEMPERATURA,
    ) -> None:
        self.janela_k = janela_k
        self.iou_limiar = iou_limiar
        self.min_hits = min_hits
        self.max_ausente = max_ausente
        self.limiar_chow = limiar_chow
        self.tau = tau
        self._prox_id = 1
        self.rastros: dict[int, RastroDigito] = {}

    def reset(self) -> None:
        self.rastros.clear()
        self._prox_id = 1

    def atualizar(
        self, deteccoes: list[DeteccaoSegmento], probs_lote: np.ndarray
    ) -> list[RastroDigito]:
        """Associa detecções do quadro atual aos rastros ativos e retorna rastros visíveis."""
        ids_ativos = list(self.rastros.keys())
        rastros_usados: set[int] = set()
        dets_usadas: set[int] = set()

        # Matriz de similaridade (IoU principal, centróide como fallback)
        pares: list[tuple[float, int, int]] = []
        for tid in ids_ativos:
            r = self.rastros[tid]
            for j, det in enumerate(deteccoes):
                iou = calcular_iou(r.bbox, det.bbox)
                if iou >= self.iou_limiar:
                    pares.append((iou + 1.0, tid, j))
                else:
                    dist = _dist_centroide_norm(r.bbox, det.bbox)
                    if dist <= DIST_CENTROID_MAX_NORM:
                        pares.append((1.0 - dist / DIST_CENTROID_MAX_NORM, tid, j))

        pares.sort(key=lambda t: -t[0])
        for _, tid, j in pares:
            if tid in rastros_usados or j in dets_usadas:
                continue
            rastros_usados.add(tid)
            dets_usadas.add(j)
            self.rastros[tid].atualizar(
                deteccoes[j].bbox,
                deteccoes[j].linha,
                probs_lote[j],
                self.limiar_chow,
                self.tau,
            )

        # Incrementa ausência e remove rastros encerrados
        for tid in ids_ativos:
            if tid not in rastros_usados:
                self.rastros[tid].ausente += 1
                if self.rastros[tid].ausente > self.max_ausente:
                    del self.rastros[tid]

        # Cria novos rastros para detecções não associadas
        for j, det in enumerate(deteccoes):
            if j in dets_usadas:
                continue
            tid = self._prox_id
            self._prox_id += 1
            novo = RastroDigito(
                track_id=tid,
                bbox=det.bbox,
                linha=det.linha,
                historico_probs=deque(maxlen=self.janela_k),
                hits=0,
            )
            novo.atualizar(det.bbox, det.linha, probs_lote[j], self.limiar_chow, self.tau)
            self.rastros[tid] = novo

        # Retorna apenas rastros estáveis presentes no quadro atual (elimina fantasmas/piscadas)
        visiveis = [
            r
            for r in self.rastros.values()
            if r.ausente == 0 and r.hits >= self.min_hits
        ]
        visiveis.sort(key=lambda r: (r.linha, r.bbox[0]))
        return visiveis
