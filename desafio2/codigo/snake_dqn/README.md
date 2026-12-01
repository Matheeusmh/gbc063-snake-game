# Snake DQN — GBC063 Inteligência Artificial (UFU)

Implementação de **Deep Q-Network (DQN)** para o jogo Snake, adaptado para suportar **obstáculos estáticos de 1 célula gerados aleatoriamente na grade**. Projeto desenvolvido para a disciplina GBC063 — Aprendizado por Reforço.

---

## 1. Instalação e Ambiente

Com o ambiente virtual ativado:
```bash
pip install -r requirements.txt
```

---

## 2. Sequência de Comandos Práticos

### A. Execuções com Obstáculos (Comparativo Principal)
```bash
# 1. Treinar na grade 10×10 com 3 obstáculos aleatórios (800 episódios)
python train.py --grid-size 10 --num-obstacles 3 --episodes 800 --run-name dqn_obs3 --seed 0

# 2. Avaliar e gerar os gráficos de desempenho
python evaluate.py --run-name dqn_obs3 --episodes 100

# 3. Gerar animação GIF da partida da cobra desviando dos obstáculos
python play.py --run-name dqn_obs3 --seed 42 --fps 6

# 4. (Opcional) Testar o modelo já treinado com mais ou menos obstáculos sem retreinar:
python play.py --run-name dqn_obs3 --num-obstacles 5
```

### B. Execuções Clássicas sem Obstáculos (Grade 10×10 e 20×20)
```bash
# Treinar na grade 10×10 limpa (sem obstáculos)
python train.py --grid-size 10 --episodes 2000 --run-name g10 --seed 0

# Avaliar g10
python evaluate.py --run-name g10

# Treinar na grade 20×20
python train.py --grid-size 20 --episodes 3000 --run-name g20 --seed 0

# Comparar g10 vs g20
python compare.py --runs g10 g20
```

### C. Teste Rápido (Smoke Test — 20 episódios)
```bash
python train.py --smoke-test --run-name smoke --num-obstacles 2
```

---

## 3. Onde Ficam os Arquivos Gerados

Os resultados de cada execução são salvos na pasta `results/<run-name>/`:

```
results/
├── dqn_obs3/
│   ├── train_log.csv       ← Log de treino por episódio
│   ├── eval.csv            ← Resultados de 100 partidas de avaliação
│   ├── config.json         ← Configurações e hiperparâmetros
│   ├── model.pt            ← Pesos do modelo treinado
│   ├── model_best.pt       ← Modelo com melhor pontuação média
│   ├── training_curves.png ← Curvas de recompensa e pontuação (Slide de Treino)
│   ├── training_extra.png  ← Curvas de decaimento do ε e perda Huber
│   ├── eval_comparison.png ← Boxplot comparando DQN vs Guloso vs Aleatório
│   └── game.gif            ← Animação da partida com obstáculos
└── g10/ ...
```

---

## 4. Comparação Direta DQN vs. PPO

Para gerar o gráfico comparando a execução do DQN contra a do PPO:
```bash
# Estando na pasta raiz do código (codigo/):
python compare_dqn_ppo.py --dqn-run dqn_obs3 --ppo-run ppo_obs3 --output comparison_dqn_ppo.png
```

---

## 5. Dúvida Frequente: Preciso treinar para cada quantidade de obstáculos?

**Não!** O agente **não precisa ser retreinado para cada quantidade de obstáculos**.
* O vetor de observação da cobra possui apenas **11 valores locais**: os 3 primeiros (`perigo_frente`, `perigo_direita`, `perigo_esquerda`) apenas indicam se a célula vizinha imediata é perigosa (seja parede, corpo ou obstáculo).
* A rede neural **não sabe quantos obstáculos existem no total no mapa** — ela aprende apenas uma política local de sobrevivência e busca por comida.
* Por isso, um modelo treinado com 3 obstáculos pode jogar com 0, 1, 5 ou 8 obstáculos usando `--num-obstacles <qtd>` no `play.py` ou `evaluate.py`.
