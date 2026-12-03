"""Executa os experimentos obrigatórios E1, E2, E3 e E4 (Seção 6) e gera todas as figuras."""

from __future__ import annotations

import json
import os
import time

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix
from torchvision import datasets

from src.config import (
    ADAPTIVE_C_PADRAO,
    CSV_BASE_QUADRO,
    DIR_BASE_QUADRO,
    DIR_FIGURAS,
    DIR_MODELOS,
    DIR_RESULTADOS,
    DIR_VIDEOS,
    LIMIAR_CHOW_TEORICO,
    RAIZ,
    SEED,
    TAU_TEMPERATURA,
)
from src.decisao import decidir_chow, fusao_bayesiana, fusao_media, fusao_voto
from src.modelos import carregar_modelo, criar_preditor_rapido
from src.percepcao import estimar_altura_pinhole, preprocessar_quadro, segmentar_quadro
from src.pipeline import PipelineTempoReal


def _gerar_figuras_e1(e1: dict) -> None:
    # 1. Curvas de perda e acurácia (2x2 para os 4 modelos)
    modelos = ["MLP", "LeNet-5", "CNN_sem_aumento", "CNN_Equipe"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
    for ax, nome in zip(axes.ravel(), modelos):
        h = e1["historicos"][nome]
        ep = np.arange(1, len(h["loss"]) + 1)
        melhor = int(np.argmin(h["val_loss"])) + 1
        ax.plot(ep, h["loss"], label="Treino (perda)", color="#1f77b4")
        ax.plot(ep, h["val_loss"], label="Validação (perda)", color="#ff7f0e")
        ax.axvline(melhor, ls="--", color="gray", alpha=0.8, label=f"Melhor época ({melhor})")
        ax2 = ax.twinx()
        ax2.plot(ep, h["val_accuracy"], label="Validação (acc)", color="#2ca02c", ls=":")
        ax2.set_ylim(0.85, 1.005)
        ax.set_title(f"{nome} | val_acc={max(h['val_accuracy']):.4f}")
        ax.set_xlabel("Época")
        ax.set_ylabel("Perda (entropia cruzada)")
        ax2.set_ylabel("Acurácia")
        lines1, labels1 = ax.get_legend_handles_labels()
        lines2, labels2 = ax2.get_legend_handles_labels()
        ax.legend(lines1 + lines2, labels1 + labels2, fontsize=7.5, loc="center right")
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e1_curvas_treino.png", dpi=160)
    plt.close(fig)

    # 2. Teste de deslocamento 0..6 px
    desl = e1["deslocamento_0_6"]
    xs = desl["deslocamentos"]
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    cores = {"MLP": "#d62728", "LeNet-5": "#ff7f0e", "CNN_sem_aumento": "#1f77b4", "CNN_Equipe": "#2ca02c"}
    for nome in modelos:
        ax.plot(xs, desl["acuracias"][nome], marker="o", linewidth=2, label=nome, color=cores[nome])
    ax.set_xlabel("Deslocamento horizontal no teste MNIST (pixels)")
    ax.set_ylabel("Acurácia")
    ax.set_title("E1 – Teste de Deslocamento (0 a 6 px): Tolerância Espacial")
    ax.set_ylim(0.0, 1.05)
    ax.grid(alpha=0.3)
    ax.legend()
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e1_deslocamento.png", dpi=160)
    plt.close(fig)


def _gerar_diagrama_ciclo() -> None:
    fig, ax = plt.subplots(figsize=(11, 3.3))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 34)
    ax.axis("off")

    etapas = [
        (2, "1. Captura", "Sensor: Câmera\n(OpenCV / Vídeo)", "Unid. 1–2 (Agente)"),
        (21.5, "2. Percepção", "Cinza, Adaptativa,\nMorfologia, CC, 28x28", "Unid. 9B (Visão)"),
        (41, "3. Reconhecimento", "Lote único na CNN\nP(c | x) via Softmax", "Unid. 8 & 9A (RN/CNN)"),
        (60.5, "4. Decisão", "Rastro IoU + Bayes\nRegra de Chow (?)", "Unid. 7 (Incerteza)"),
        (80, "5. Exibição", "Caixas, linhas, FPS\nModo Depuração", "Unid. 1–2 (Atuador)"),
    ]
    for x, titulo, desc, unid in etapas:
        rect = patches.FancyBboxPatch(
            (x, 6), 17, 21, boxstyle="round,pad=0.6,rounding_size=1.5",
            linewidth=1.5, edgecolor="#1b4f72", facecolor="#eaf2f8"
        )
        ax.add_patch(rect)
        ax.text(x + 8.5, 24.5, titulo, ha="center", va="center", fontsize=9.5, fontweight="bold", color="#154360")
        ax.text(x + 8.5, 16.5, desc, ha="center", va="center", fontsize=8, color="#1c2833")
        ax.text(x + 8.5, 9.0, unid, ha="center", va="center", fontsize=7.8, fontweight="bold", color="#7d3c98")

    for x_ini in [19.6, 39.1, 58.6, 78.1]:
        ax.annotate("", xy=(x_ini + 1.4, 16.5), xytext=(x_ini - 0.1, 16.5),
                    arrowprops=dict(arrowstyle="->", lw=1.8, color="#1b4f72"))

    ax.text(50, 31.2, "Ciclo de Processamento por Quadro do Agente Perceptivo (Seção 3.2 e 4.1)",
            ha="center", va="center", fontsize=11, fontweight="bold", color="#1b2631")
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "diagrama_ciclo_agente.png", dpi=160)
    plt.close(fig)


def _gerar_figuras_percepcao() -> None:
    cena_path = DIR_VIDEOS / "iluminacao_reflexo.png"
    cena = cv2.imread(str(cena_path))
    if cena is None:
        return

    # 1. Comparação Otsu vs Adaptativa sob iluminação não uniforme e reflexo
    prep_otsu = preprocessar_quadro(cena, usar_otsu=True)
    prep_adap = preprocessar_quadro(cena, usar_otsu=False, c_adapt=ADAPTIVE_C_PADRAO)

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].imshow(cv2.cvtColor(cena, cv2.COLOR_BGR2RGB))
    axes[0].set_title("Cena com sombra + reflexo")
    axes[1].imshow(prep_otsu["binaria_bruta"], cmap="gray")
    axes[1].set_title("Limiarização Global de Otsu (1979)")
    axes[2].imshow(prep_adap["binaria"], cmap="gray")
    axes[2].set_title("Limiarização Adaptativa + Morfologia")
    for a in axes:
        a.axis("off")
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "percepcao_otsu_vs_adaptativa.png", dpi=160)
    plt.close(fig)

    # 2. Figura completa com todas as etapas aplicadas ao mesmo quadro + MNIST lado a lado
    ds_mnist_t = datasets.MNIST(root=str(RAIZ / "dados_mnist"), train=False, download=True)
    x_test_mnist = ds_mnist_t.data.numpy()
    y_test_mnist = ds_mnist_t.targets.numpy()
    dets, prep, _ = segmentar_quadro(cena, roi_abs=(120, 150, 960, 460))
    vis_caixas = cena.copy()
    cv2.rectangle(vis_caixas, (120, 150), (960, 460), (255, 160, 0), 2)
    for d in dets:
        x, y, w, h = d.bbox
        cv2.rectangle(vis_caixas, (x, y), (x + w, y + h), (0, 200, 0), 2)

    classes_cena = [4, 2, 0, 7, 9, 5]
    fig = plt.figure(figsize=(13, 6.5))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.2, 0.9, 0.9])

    ax0 = fig.add_subplot(gs[0, 0:2])
    ax0.imshow(cv2.cvtColor(cena, cv2.COLOR_BGR2RGB))
    ax0.set_title("1. Quadro original")
    ax0.axis("off")

    ax1 = fig.add_subplot(gs[0, 2:4])
    ax1.imshow(prep["binaria"], cmap="gray")
    ax1.set_title("2. Binarizada + Morfologia (ROI)")
    ax1.axis("off")

    ax2 = fig.add_subplot(gs[0, 4:6])
    ax2.imshow(cv2.cvtColor(vis_caixas, cv2.COLOR_BGR2RGB))
    ax2.set_title("3. Componentes segmentados")
    ax2.axis("off")

    for j in range(min(6, len(dets))):
        ax_q = fig.add_subplot(gs[1, j])
        ax_q.imshow(dets[j].recorte_28[:, :, 0], cmap="gray")
        ax_q.set_title(f"Recorte 28x28 (#{j+1})", fontsize=8.5)
        ax_q.axis("off")

        cls = classes_cena[j] if j < len(classes_cena) else 0
        idx_m = int(np.where(y_test_mnist == cls)[0][0])
        ax_m = fig.add_subplot(gs[2, j])
        ax_m.imshow(x_test_mnist[idx_m], cmap="gray")
        ax_m.set_title(f"MNIST classe {cls}", fontsize=8.5)
        ax_m.axis("off")

    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "percepcao_etapas_mnist.png", dpi=160)
    plt.close(fig)


def _carregar_recortes_pipeline(df_sub: pd.DataFrame) -> np.ndarray:
    """Roda a percepção completa sobre as cenas do CSV para medir E2 com o pipeline completo."""
    xs = []
    for _, row in df_sub.iterrows():
        cena_path = DIR_BASE_QUADRO / str(row["cena"])
        cena = cv2.imread(str(cena_path))
        if cena is not None:
            dets, prep, _ = segmentar_quadro(cena, roi_abs=None, c_adapt=ADAPTIVE_C_PADRAO)
            if dets:
                # Se houve segmentação, escolhe o componente mais central (ou maior)
                dets_ord = sorted(dets, key=lambda d: -(d.bbox[2] * d.bbox[3]))
                xs.append(dets_ord[0].recorte_28)
                continue
        # Fallback: usa o recorte normalizado já salvo
        rec = cv2.imread(str(DIR_BASE_QUADRO / str(row["arquivo"])), cv2.IMREAD_GRAYSCALE)
        xs.append((rec.astype("float32") / 255.0)[..., None])
    return np.stack(xs, axis=0).astype("float32")


def _avaliar_fusao_e_calibracao(modelo_cnn, x_val_dig: np.ndarray, y_val_dig: np.ndarray, x_val_int: np.ndarray) -> dict:
    """Compara fusão bayesiana, média e voto na validação e calibra o limiar de Chow."""
    rng = np.random.default_rng(SEED + 99)
    predizer = criar_preditor_rapido(modelo_cnn)

    # Gera sequências de k=6 quadros perturbados para cada amostra de validação
    def simular_sequencia(x_base: np.ndarray, k: int = 6) -> np.ndarray:
        seqs = []
        for img in x_base:
            quadros = []
            for _ in range(k):
                # Pequeno tremor/ruído típico de vídeo consecutivo
                ang = rng.uniform(-3.0, 3.0)
                tx, ty = rng.uniform(-1.0, 1.0, size=2)
                M = cv2.getRotationMatrix2D((14, 14), ang, rng.uniform(0.96, 1.04))
                M[0, 2] += tx
                M[1, 2] += ty
                w_img = cv2.warpAffine(img[:, :, 0], M, (28, 28), borderValue=0.0)
                w_img = np.clip(w_img + rng.normal(0.0, 0.03, (28, 28)), 0.0, 1.0).astype("float32")
                quadros.append(w_img[..., None])
            seqs.append(predizer(np.stack(quadros, axis=0)))
        return np.stack(seqs, axis=0)  # (N, k, 10)

    seqs_dig = simular_sequencia(x_val_dig, k=6)
    seqs_int = simular_sequencia(x_val_int, k=6)

    post_bayes = np.array([fusao_bayesiana(s, tau=TAU_TEMPERATURA) for s in seqs_dig])
    post_media = np.array([fusao_media(s) for s in seqs_dig])
    post_voto = np.array([fusao_voto(s) for s in seqs_dig])

    post_bayes_int = np.array([fusao_bayesiana(s, tau=TAU_TEMPERATURA) for s in seqs_int])

    # Varredura de limiar na validação (pontuação Tabela 3: +1 acerto, 0 rej, -1 erro, +1 intruso rej, -1 intruso aceito)
    limiares = np.round(np.linspace(0.40, 0.95, 23), 3)
    pontos_por_limiar = []
    taxa_aceite_intruso = []
    taxa_acerto_dig = []

    n_total = len(y_val_dig) + len(x_val_int)
    for thr in limiares:
        pts = 0
        acertos = 0
        for p, y_true in zip(post_bayes, y_val_dig):
            c_dec, _, _ = decidir_chow(p, limiar=float(thr))
            if c_dec is None:
                pts += 0
            elif c_dec == int(y_true):
                pts += 1
                acertos += 1
            else:
                pts -= 1
        int_aceitos = 0
        for p in post_bayes_int:
            c_dec, _, _ = decidir_chow(p, limiar=float(thr))
            if c_dec is None:
                pts += 1
            else:
                pts -= 1
                int_aceitos += 1
        pontos_por_limiar.append(max(0.0, pts) / n_total)
        taxa_aceite_intruso.append(int_aceitos / max(1, len(x_val_int)))
        taxa_acerto_dig.append(acertos / max(1, len(y_val_dig)))

    melhor_idx = int(np.argmax(pontos_por_limiar))
    limiar_otimo = float(limiares[melhor_idx])

    # Figura da calibração de Chow
    fig, ax = plt.subplots(figsize=(8, 4.3))
    ax.plot(limiares, pontos_por_limiar, marker="o", label="Nota Tabela 3 (validação)", color="#1f77b4")
    ax.plot(limiares, taxa_acerto_dig, ls="--", label="Taxa de dígitos corretos", color="#2ca02c")
    ax.plot(limiares, taxa_aceite_intruso, ls=":", label="Taxa de intrusos aceitos (erro)", color="#d62728")
    ax.axvline(LIMIAR_CHOW_TEORICO, color="gray", ls="-.", label=f"Teórico ({LIMIAR_CHOW_TEORICO:.2f})")
    ax.axvline(limiar_otimo, color="#9467bd", ls="-", label=f"Calibrado ({limiar_otimo:.2f})")
    ax.set_xlabel("Limiar de confiança da regra de Chow")
    ax.set_ylabel("Proporção / Nota normalizada")
    ax.set_title("Calibração do Limiar de Rejeição na Validação da Base do Quadro")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e4_calibracao_chow.png", dpi=160)
    plt.close(fig)

    acc_bayes = float(np.mean(post_bayes.argmax(axis=1) == y_val_dig))
    acc_media = float(np.mean(post_media.argmax(axis=1) == y_val_dig))
    acc_voto = float(np.mean(post_voto.argmax(axis=1) == y_val_dig))

    return {
        "acc_val_bayes": round(acc_bayes, 4),
        "acc_val_media": round(acc_media, 4),
        "acc_val_voto": round(acc_voto, 4),
        "limiar_teorico": LIMIAR_CHOW_TEORICO,
        "limiar_calibrado": limiar_otimo,
        "nota_val_teorico": round(float(pontos_por_limiar[int(np.argmin(np.abs(limiares - LIMIAR_CHOW_TEORICO)))]), 4),
        "nota_val_calibrado": round(float(pontos_por_limiar[melhor_idx]), 4),
    }


def _rodar_video_experimento(video_path, modelo, limiar_chow: float, salvar_frame_idx: int | None = None) -> dict:
    cap = cv2.VideoCapture(str(video_path))
    pipe = PipelineTempoReal(modelo=modelo, limiar_chow=limiar_chow)
    quadros = 0
    total_anuncios = 0
    frame_salvo = None
    leitura_estavel = []

    while True:
        tc0 = time.perf_counter()
        ok, fr = cap.read()
        t_cap = (time.perf_counter() - tc0) * 1000.0
        if not ok:
            break
        desenhar = (salvar_frame_idx is not None and quadros == salvar_frame_idx)
        res = pipe.processar_quadro(fr, t_captura_ms=t_cap, desenhar=desenhar)
        total_anuncios += len(res["rastros"])
        if salvar_frame_idx is not None and quadros == salvar_frame_idx:
            frame_salvo = res["imagem"]
            leitura_estavel = res["linhas"]
        quadros += 1
    cap.release()

    lats = pipe.historico_latencias_ms
    medias = {k: round(float(np.mean([x[k] for x in lats])), 3) for k in lats[0]} if lats else {}
    fps_medio = round(1000.0 / max(1e-6, medias.get("total_ms", 1.0)), 2)

    return {
        "quadros": quadros,
        "total_anuncios": total_anuncios,
        "latencias_medias_ms": medias,
        "fps_medio": fps_medio,
        "leitura_estavel": leitura_estavel,
        "frame_salvo": frame_salvo,
    }


def _avaliar_pontuacao_e4(linhas_lidas: list[str], linhas_gabarito: list[str]) -> dict:
    """Pontua as 3 sequências pela Tabela 3 do PP02."""
    pontos = 0
    acertos = 0
    rejeitados = 0
    erros_digito = 0
    intrusos_rej = 0
    intrusos_erro = 0
    fantasmas = 0
    detalhes_erros = []
    n_total = sum(len(s) for s in linhas_gabarito)

    for li, esp in enumerate(linhas_gabarito):
        obt = linhas_lidas[li] if li < len(linhas_lidas) else ""
        # Alinhamento simples posição a posição até o máximo
        m_len = max(len(esp), len(obt))
        for ci in range(m_len):
            ch_e = esp[ci] if ci < len(esp) else None
            ch_o = obt[ci] if ci < len(obt) else None
            if ch_e is None:
                # Exibido onde nada foi escrito
                pontos -= 1
                fantasmas += 1
                detalhes_erros.append(f"L{li+1}[{ci}]: fantasma '{ch_o}'")
            elif ch_e == "?":
                # Símbolo intruso no gabarito
                if ch_o == "?":
                    pontos += 1
                    intrusos_rej += 1
                elif ch_o is None:
                    pontos += 0
                    rejeitados += 1
                    detalhes_erros.append(f"L{li+1}[{ci}]: intruso não detectado")
                else:
                    pontos -= 1
                    intrusos_erro += 1
                    detalhes_erros.append(f"L{li+1}[{ci}]: intruso aceito como '{ch_o}'")
            else:
                # Dígito real
                if ch_o == ch_e:
                    pontos += 1
                    acertos += 1
                elif ch_o == "?" or ch_o is None:
                    pontos += 0
                    rejeitados += 1
                    detalhes_erros.append(f"L{li+1}[{ci}]: dígito '{ch_e}' rejeitado/ausente ('{ch_o}')")
                else:
                    pontos -= 1
                    erros_digito += 1
                    detalhes_erros.append(f"L{li+1}[{ci}]: '{ch_e}' lido como '{ch_o}'")

    nota = max(0, pontos) / max(1, n_total)
    return {
        "n_caracteres": n_total,
        "pontos": pontos,
        "nota": round(float(nota), 4),
        "acertos_digito": acertos,
        "rejeitados_digito": rejeitados,
        "erros_digito": erros_digito,
        "intrusos_rejeitados": intrusos_rej,
        "intrusos_aceitos": intrusos_erro,
        "fantasmas": fantasmas,
        "detalhes_erros": detalhes_erros,
    }


def main() -> None:
    DIR_FIGURAS.mkdir(parents=True, exist_ok=True)
    with open(DIR_RESULTADOS / "e1_treino.json", "r", encoding="utf-8") as f:
        e1 = json.load(f)

    # Figuras de E1, diagrama do agente e percepção
    _gerar_figuras_e1(e1)
    _gerar_diagrama_ciclo()
    _gerar_figuras_percepcao()
    pinhole = estimar_altura_pinhole()

    # Carrega Base do Quadro e modelos treinados
    df = pd.read_csv(CSV_BASE_QUADRO)
    df_val_dig = df[(df["conjunto"] == "validacao") & (df["eh_intruso"] == 0)].reset_index(drop=True)
    df_val_int = df[(df["conjunto"] == "validacao") & (df["eh_intruso"] == 1)].reset_index(drop=True)
    df_tst_dig = df[(df["conjunto"] == "teste") & (df["eh_intruso"] == 0)].reset_index(drop=True)
    df_tst_int = df[(df["conjunto"] == "teste") & (df["eh_intruso"] == 1)].reset_index(drop=True)

    x_val_dig = _carregar_recortes_pipeline(df_val_dig)
    y_val_dig = df_val_dig["rotulo"].astype(int).to_numpy()
    x_val_int = _carregar_recortes_pipeline(df_val_int)

    x_tst_dig = _carregar_recortes_pipeline(df_tst_dig)
    y_tst_dig = df_tst_dig["rotulo"].astype(int).to_numpy()
    x_tst_int = _carregar_recortes_pipeline(df_tst_int)

    modelos = {
        "MLP": carregar_modelo(DIR_MODELOS / "mlp_mnist.pt"),
        "LeNet-5": carregar_modelo(DIR_MODELOS / "lenet5_mnist.pt"),
        "CNN_sem_aumento": carregar_modelo(DIR_MODELOS / "cnn_sem_aumento_mnist.pt"),
        "CNN_Equipe": carregar_modelo(DIR_MODELOS / "cnn_equipe_mnist.pt"),
    }

    # E2: Abismo MNIST -> Base do Quadro
    e2_modelos = []
    acc_mnist_map = {r["modelo"]: r["teste_acuracia"] for r in e1["resumo_e1"]}
    for nome, mod in modelos.items():
        probs = criar_preditor_rapido(mod)(x_tst_dig)
        pred = probs.argmax(axis=1)
        acc_q = float(np.mean(pred == y_tst_dig))
        e2_modelos.append(
            {
                "modelo": nome,
                "acc_mnist_teste": acc_mnist_map[nome],
                "acc_quadro_teste": round(acc_q, 4),
                "queda_dominio_pp": round((acc_mnist_map[nome] - acc_q) * 100.0, 2),
            }
        )

    # Acurácia por condição na CNN_Equipe
    predizer_cnn = criar_preditor_rapido(modelos["CNN_Equipe"])
    probs_cnn = predizer_cnn(x_tst_dig)
    pred_cnn = probs_cnn.argmax(axis=1)
    conf_cnn = probs_cnn.max(axis=1)
    por_condicao = {}
    for cond in ["referencia", "distancia_3m", "iluminacao", "angulo_30"]:
        mask = (df_tst_dig["condicao"] == cond).to_numpy()
        por_condicao[cond] = round(float(np.mean(pred_cnn[mask] == y_tst_dig[mask])), 4)

    # Matriz de confusão e exemplos de erros na Base do Quadro
    cm_q = confusion_matrix(y_tst_dig, pred_cnn, labels=list(range(10)))
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    ax.imshow(cm_q, cmap="Blues")
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set_xlabel("Classe prevista")
    ax.set_ylabel("Classe verdadeira")
    ax.set_title("E2 – Matriz de Confusão na Base do Quadro (Teste, CNN da Equipe)")
    for i in range(10):
        for j in range(10):
            ax.text(
                j, i, cm_q[i, j], ha="center", va="center",
                color="white" if cm_q[i, j] > cm_q.max() / 2 else "black", fontsize=9,
            )
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e2_matriz_confusao_quadro.png", dpi=160)
    plt.close(fig)

    # Exemplos de erros (ou piores confianças se poucos erros)
    erros_idx = np.where(pred_cnn != y_tst_dig)[0]
    if len(erros_idx) < 5:
        ordem_vis = np.argsort(conf_cnn)[:10]
        titulo_err = "E2 – Exemplos com erros ou menor confiança (Base do Quadro)"
    else:
        ordem_vis = erros_idx[np.argsort(-conf_cnn[erros_idx])][:10]
        titulo_err = "E2 – Exemplos de erros na Base do Quadro (verdadeiro -> previsto)"

    fig, axes = plt.subplots(2, 5, figsize=(11, 4.6))
    for a, idx in zip(axes.ravel(), ordem_vis):
        a.imshow(x_tst_dig[idx, :, :, 0], cmap="gray")
        cond_i = df_tst_dig.iloc[idx]["condicao"]
        a.set_title(f"{y_tst_dig[idx]}->{pred_cnn[idx]} ({conf_cnn[idx]:.2f})\n{cond_i}", fontsize=8.5)
        a.axis("off")
    fig.suptitle(titulo_err, fontsize=11)
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e2_exemplos_erros.png", dpi=160)
    plt.close(fig)

    # Validação: Fusão temporal e calibração de Chow
    calibracao = _avaliar_fusao_e_calibracao(modelos["CNN_Equipe"], x_val_dig, y_val_dig, x_val_int)
    limiar_cal = calibracao["limiar_calibrado"]

    # Avaliação de rejeição de intrusos no teste
    probs_int_tst = predizer_cnn(x_tst_int)
    rejeitados_int = int(np.sum(probs_int_tst.max(axis=1) < limiar_cal))
    taxa_rej_int = round(rejeitados_int / max(1, len(x_tst_int)), 4)

    # E3 e E4: Execução do pipeline em vídeo gravado (ensaio geral + quadro vazio)
    res_vazio = _rodar_video_experimento(
        DIR_VIDEOS / "quadro_vazio.mp4", modelos["CNN_Equipe"], limiar_cal
    )
    res_e4 = _rodar_video_experimento(
        DIR_VIDEOS / "ensaio_geral_e4.mp4",
        modelos["CNN_Equipe"],
        limiar_cal,
        salvar_frame_idx=340,
    )
    if res_e4["frame_salvo"] is not None:
        cv2.imwrite(str(DIR_FIGURAS / "e4_ensaio_frame.png"), res_e4["frame_salvo"])

    gabarito_e4 = ["62900?10", "9874?321", "0212?026"]
    pont_e4 = _avaliar_pontuacao_e4(res_e4["leitura_estavel"], gabarito_e4)

    # Gráfico E3: latência por etapa do ciclo
    lats = res_e4["latencias_medias_ms"]
    etapas_k = ["captura_ms", "percepcao_ms", "reconhecimento_ms", "decisao_ms", "exibicao_ms"]
    etapas_lbl = ["Captura", "Percepção", "Reconhecimento", "Decisão", "Exibição"]
    vals_ms = [lats.get(k, 0.0) for k in etapas_k]

    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bars = ax.bar(etapas_lbl, vals_ms, color=["#5d6d7e", "#2e86c1", "#28b463", "#884ea0", "#d4ac0d"])
    for b, v in zip(bars, vals_ms):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.3, f"{v:.2f} ms", ha="center", fontsize=9)
    ax.set_ylabel("Latência média por quadro (ms)")
    ax.set_ylim(0, max(vals_ms) * 1.18 if vals_ms else 10.0)
    ax.set_title(f"E3 – Desempenho em Tempo Real (FPS médio = {res_e4['fps_medio']:.1f} | Total = {lats.get('total_ms', 0):.2f} ms)")
    ax.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(DIR_FIGURAS / "e3_latencia_etapas.png", dpi=160)
    plt.close(fig)

    resumo = {
        "pinhole": pinhole,
        "e1": e1,
        "e2": {
            "modelos": e2_modelos,
            "por_condicao_cnn_equipe": por_condicao,
            "intrusos_teste_total": int(len(x_tst_int)),
            "intrusos_rejeitados": rejeitados_int,
            "taxa_rejeicao_intrusos": taxa_rej_int,
            "base_quadro_resumo": {
                "total": int(len(df)),
                "digitos": int((df["eh_intruso"] == 0).sum()),
                "intrusos": int((df["eh_intruso"] == 1).sum()),
                "escritores": sorted(df["escritor"].unique().tolist()),
                "splits": df.groupby(["conjunto", "eh_intruso"]).size().to_dict(),
            },
        },
        "calibracao_e_fusao": calibracao,
        "e3": {
            "fps_medio": res_e4["fps_medio"],
            "latencias_ms": res_e4["latencias_medias_ms"],
            "quadro_vazio_anuncios": res_vazio["total_anuncios"],
            "quadro_vazio_quadros": res_vazio["quadros"],
        },
        "e4": {
            "gabarito": gabarito_e4,
            "leitura_obtida": res_e4["leitura_estavel"],
            "pontuacao": pont_e4,
        },
    }

    # Converte chaves de tupla para string no dict de splits
    resumo["e2"]["base_quadro_resumo"]["splits"] = {
        f"{k[0]}_intruso{k[1]}": int(v) for k, v in resumo["e2"]["base_quadro_resumo"]["splits"].items()
    }

    with open(DIR_RESULTADOS / "resumo_experimentos.json", "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    print("\n=== E2 (ABISMO MNIST -> QUADRO) ===")
    print(pd.DataFrame(e2_modelos).to_string(index=False))
    print("Por condição (CNN_Equipe):", por_condicao)
    print(f"Intrusos rejeitados (teste): {rejeitados_int}/{len(x_tst_int)} ({taxa_rej_int*100:.1f}%)")
    print("\n=== CALIBRAÇÃO E FUSÃO (VALIDAÇÃO) ===")
    print(calibracao)
    print("\n=== E3 (TEMPO REAL) ===")
    print(f"FPS médio: {res_e4['fps_medio']} | Latências (ms): {res_e4['latencias_medias_ms']}")
    print(f"Quadro vazio (fantasmas): {res_vazio['total_anuncios']} em {res_vazio['quadros']} quadros")
    print("\n=== E4 (ENSAIO GERAL) ===")
    print("Gabarito:", gabarito_e4, "| Lido:", res_e4["leitura_estavel"])
    print("Pontuação:", pont_e4)


if __name__ == "__main__":
    main()
