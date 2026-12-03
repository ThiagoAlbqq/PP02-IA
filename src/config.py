"""Configurações globais e hiperparâmetros do projeto PP02."""

from pathlib import Path

# Diretórios principais
RAIZ = Path(__file__).resolve().parent.parent
DIR_MODELOS = RAIZ / "modelos"
DIR_RESULTADOS = RAIZ / "resultados"
DIR_FIGURAS = DIR_RESULTADOS / "figuras"
DIR_DATA_AUTORAL = RAIZ / "data"
DIR_BASE_QUADRO = RAIZ / "base_quadro"
CSV_BASE_QUADRO = DIR_BASE_QUADRO / "base_quadro.csv"
DIR_VIDEOS = RAIZ / "videos"
DIR_ENTREGAVEIS = RAIZ / "entregaveis"

# Reprodutibilidade
SEED = 42

# Treinamento MNIST
VAL_SIZE = 5000
EPOCHS = 25
BATCH_SIZE = 128
LR = 1e-3
PATIENCE = 4
AUG_COPIES = 2

# Parâmetros de câmera pinhole (Seção 4.4)
# Webcam HD padrão 1280x720 com FoV horizontal típico ~68 graus
PINHOLE_W = 1280
PINHOLE_FOV_H_DEG = 68.0
DIGITO_ALTURA_CM = 15.0
TRACO_ESPESSURA_CM = 0.5

# Parâmetros de percepção / segmentação
ROI_PADRAO_REL = (0.06, 0.10, 0.94, 0.88)  # (x0, y0, x1, y1) proporcional
BLUR_KSIZE = 5
ADAPTIVE_BLOCK_SIZE = 31
ADAPTIVE_C_PADRAO = 12
MIN_COMP_AREA = 60
MIN_COMP_H = 14
MAX_COMP_H_RATIO = 0.65
MIN_ASPECT = 0.12
MAX_ASPECT = 1.65
MIN_DENSIDADE = 0.06
MAX_DENSIDADE = 0.88
MAX_FRAG_GAP_X_RATIO = 0.45
MAX_FRAG_GAP_Y_RATIO = 0.35
SEPARAR_PROPORCAO_MIN = 1.25  # w/h acima disso tenta separar dígitos encostados

# Rastreamento e fusão temporal (Seção 4.5)
IOU_LIMIAR = 0.25
DIST_CENTROID_MAX_NORM = 1.2
JANELA_K = 10
MIN_HITS_ANUNCIO = 3
MAX_AUSENTE_QUADROS = 8
TAU_TEMPERATURA = 2.0  # atenua superconfiança entre quadros consecutivos correlacionados

# Regra de rejeição de Chow (Tabela 3: acerto +1, rejeição 0, erro -1 -> lambda_r=1, lambda_e=2)
LAMBDA_R = 1.0
LAMBDA_E = 2.0
LIMIAR_CHOW_TEORICO = 1.0 - (LAMBDA_R / LAMBDA_E)  # 0.50
LIMIAR_CHOW_CALIBRADO = 0.95  # calibrado na validação da Base do Quadro (max nota Tabela 3)

# Tempo real
ORCAMENTO_LOTE30_MS = 20.0
FPS_MINIMO = 10.0
LARGURA_PROC_MAX = 960  # reduz largura acima disso mantendo >= 10 FPS e boa resolução
