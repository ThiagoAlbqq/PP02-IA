# PP02 – Reconhecimento de Dígitos Manuscritos em Tempo Real

**Disciplina:** RUS0086 – Inteligência Artificial (UFC – Campus de Russas, Semestre 2026.2)  
**Repositório:** https://github.com/ThiagoAlbqq/PP02-IA  
**Modalidade:** A (Notebook com Python 3 + OpenCV + PyTorch)  
**Semente aleatória global:** `SEED = 42`

**Equipe (Ciência da Computação – Turma 02A):**
- Francisco Caetano da Silva Junior (Matrícula: 570208) — `caetanosil.jr@gmail.com`
- Yasmim Macedo Gonçalves (Matrícula: 569888) — `yasmimmag@alu.ufc.br`
- Thiago Celestino de Albuquerque (Matrícula: 569626) — `thiago.ce.al@gmail.com`
- Francineide Nascimento Costa de Oliveira (Matrícula: 574232) — `frneide@alu.ufc.br`

---

## 1. Estrutura do Projeto

- `src/config.py`: hiperparâmetros globais, câmera *pinhole*, percepção, rastreamento e regra de Chow.
- `src/modelos.py`: MLP, LeNet-5 (61.706 parâmetros), CNN da equipe (28.522 parâmetros, <= 20 ms/lote30 em CPU), aumento de dados orientado ao quadro e inferência em CPU com `torch.inference_mode()`.
- `src/percepcao.py`: estimativa *pinhole*, pré-processamento (cinza, suavização, Otsu vs. limiarização adaptativa, morfologia), segmentação (componentes conexos, filtros, junção de fragmentos, separação de encostados, agrupamento em linhas) e normalização no padrão MNIST 28×28.
- `src/decisao.py`: rastreamento por IoU, fusão temporal bayesiana ingênua (com atenuação de temperatura), comparação com média/voto e regra de rejeição ótima de Chow (1970).
- `src/pipeline.py`: ciclo de 5 etapas por quadro (Captura, Percepção, Reconhecimento, Decisão, Exibição) com modo de depuração e telemetria de latência/FPS.
- `run_treino.py`: treina MLP, LeNet-5, CNN sem aumento e CNN da equipe no MNIST, avalia no teste, mede latência CPU e executa o teste de deslocamento (0–6 px).
- `scripts/montar_base_local.py`: monta a `base_quadro/` (1.200 recortes de dígitos a partir dos 300 dígitos autorais em `data/` nas 4 condições + 90 símbolos intrusos) e gera vídeos reproduzíveis (`videos/`).
- `coletar_base.py`: ferramenta interativa via webcam/imagem para coletar novos dígitos reais no quadro seguindo a sequência `0 1 2 3 4 5 6 7 8 9`.
- `run_experimentos.py`: executa os experimentos obrigatórios E1, E2, E3 e E4, calibra o limiar de Chow na validação e gera todas as figuras em `resultados/figuras/`.
- `run_aovivo.py`: executa o sistema completo ao vivo na webcam ou sobre vídeo gravado.
- `scripts/gerar_entregaveis.py`: gera `entregaveis/Relatorio_PP02.pdf` e `entregaveis/Apresentacao_PP02.pdf`.

---

## 2. Instalação de Dependências

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

---

## 3. Comandos de Execução (1 comando por tarefa)

### Treinamento no MNIST (E1)
```powershell
.venv\Scripts\python.exe run_treino.py
```

### Montar Base do Quadro e Vídeos Reproduzíveis
```powershell
.venv\Scripts\python.exe -m scripts.montar_base_local
```

### Executar Todos os Experimentos (E1–E4) e Gerar Figuras
```powershell
.venv\Scripts\python.exe run_experimentos.py
```

### Aplicação em Tempo Real (Ao Vivo na Webcam)
```powershell
.venv\Scripts\python.exe run_aovivo.py
```
Teclas durante a execução ao vivo:
- `D`: alterna modo de depuração (exibe binarizada e recortes 28×28 entregues à CNN).
- `R`: seleciona nova Região de Interesse (ROI) no quadro.
- `+` / `-`: ajusta a constante `C` da limiarização adaptativa (apenas antes do "pronto").
- `Q` ou `ESC`: encerra.

### Aplicação sobre Vídeo Gravado (Modo Reproduzível)
```powershell
.venv\Scripts\python.exe run_aovivo.py --video videos\ensaio_geral_e4.mp4 --debug
```

### Coleta Presencial Rápida no Quadro (Opcional para expandir Base do Quadro)
```powershell
.venv\Scripts\python.exe coletar_base.py --escritor E1 --condicao referencia --conjunto treino
```
