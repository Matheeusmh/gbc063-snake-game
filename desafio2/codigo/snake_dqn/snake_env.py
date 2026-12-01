import argparse
import numpy as np


class SnakeEnv:
    _DIR_SYMBOLS = {
        (-1,  0): "^",   # Cima
        ( 1,  0): "v",   # Baixo
        ( 0, -1): "<",   # Esquerda
        ( 0,  1): ">",   # Direita
    }

    def __init__(self, grid_size: int = 10, seed: int = None, num_obstacles: int = 0):
        self.grid_size = grid_size
        self.rng = np.random.RandomState(seed)
        self.num_obstacles = num_obstacles
        self.obstacles = set()

        self.snake = []               # Lista de tuplas (row, col); cabeça é snake[0]
        self.direction = (0, 1)       # Tupla (dr, dc): direção atual do movimento
        self.food = (0, 0)            # Posição (row, col) da comida
        self.steps_without_food = 0   # Contador de passos sem comer (usado para timeout)

        self.score = 0                # Total de maçãs comidas
        self.steps = 0                # Total de passos no episódio

        self.reset()

    def reset(self) -> np.ndarray:
        cy = self.grid_size // 2
        cx = self.grid_size // 2

        self.snake = [
            (cy, cx),       # Cabeça
            (cy, cx - 1),   # Corpo
            (cy, cx - 2),   # Cauda
        ]
        self.direction = (0, 1)       # Direita: (dr=0, dc=+1)
        self.steps_without_food = 0
        self.score = 0
        self.steps = 0

        # Geração aleatória de obstáculos de 1 célula na grade
        self.obstacles = set()
        if self.num_obstacles > 0:
            blocked = set(self.snake) | {(cy, cx + 1)}
            candidates = [
                (r, c)
                for r in range(self.grid_size)
                for c in range(self.grid_size)
                if (r, c) not in blocked
            ]
            if len(candidates) >= self.num_obstacles:
                chosen_idx = self.rng.choice(len(candidates), size=self.num_obstacles, replace=False)
                self.obstacles = {candidates[i] for i in chosen_idx}
            else:
                self.obstacles = set(candidates)

        self.food = self._place_food()

        return self._get_obs()

    def step(self, action: int):
        self.direction = self._turn(self.direction, action)

        head = self.snake[0]
        new_head = (head[0] + self.direction[0], head[1] + self.direction[1])

        self.steps += 1
        self.steps_without_food += 1

        if self._out_of_bounds(new_head) or (new_head in self.obstacles):
            reward = -100.0
            done = True
            info = {"score": self.score, "steps": self.steps, "truncated": False}
            return self._get_obs(), reward, done, info

        ate = (new_head == self.food)

        body_to_check = self.snake[:-1] if not ate else self.snake[:]
        if new_head in body_to_check:
            reward = -100.0
            done = True
            info = {"score": self.score, "steps": self.steps, "truncated": False}
            return self._get_obs(), reward, done, info

        self.snake.insert(0, new_head)

        if ate:
            self.score += 1
            self.steps_without_food = 0
            reward = 10.0

            if len(self.snake) == self.grid_size * self.grid_size:
                done = True
                info = {"score": self.score, "steps": self.steps, "truncated": False}
                return self._get_obs(), reward, done, info
          
            self.food = self._place_food()
        else:
            self.snake.pop()
            reward = -0.1

        truncated = self.steps_without_food > 100 * len(self.snake)
        done = truncated

        info = {
            "score": self.score,
            "steps": self.steps,
            "truncated": truncated,
        }

        return self._get_obs(), reward, done, info

    def render_ascii(self):
        head = self.snake[0]
        body_set = set(self.snake[1:])
        body_symbol = self._DIR_SYMBOLS.get(self.direction, "*")

        print("+" + "---" * self.grid_size + "+")
        for r in range(self.grid_size):
            linha = ["|"]
            for c in range(self.grid_size):
                pos = (r, c)
                if pos == head:
                    linha.append(" H ")
                elif pos in body_set:
                    linha.append(f" {body_symbol} ")
                elif pos in self.obstacles:
                    linha.append(" # ")
                elif pos == self.food:
                    linha.append(" F ")
                else:
                    linha.append(" . ")
            linha.append("|")
            print("".join(linha))
        print("+" + "---" * self.grid_size + "+")
        print(f"Passos: {self.steps} | Pontuação: {self.score} | Obstáculos: {len(self.obstacles)} | Sem comer: {self.steps_without_food}\n")

    def _turn(self, direction: tuple, action: int) -> tuple:
        dr, dc = direction
        if action == 0:
            return (dr, dc)
        elif action == 1:
            return (dc, -dr)
        elif action == 2:
            return (-dc, dr)
        else:
            raise ValueError(f"Ação inválida: {action}. Use 0, 1 ou 2.")

    def _out_of_bounds(self, pos: tuple) -> bool:
        r, c = pos
        return r < 0 or r >= self.grid_size or c < 0 or c >= self.grid_size

    def _is_dangerous(self, pos: tuple) -> bool:
        if self._out_of_bounds(pos):
            return True
        if pos in self.obstacles:
            return True
        body = self.snake[:-1] if len(self.snake) > 1 else self.snake
        return pos in body

    def _place_food(self) -> tuple:
        blocked = set(self.snake) | self.obstacles
        free_cells = [
            (r, c)
            for r in range(self.grid_size)
            for c in range(self.grid_size)
            if (r, c) not in blocked
        ]
        if not free_cells:
            return (-1, -1)  # Grade totalmente preenchida (vitória)
        idx = self.rng.randint(0, len(free_cells))
        return free_cells[idx]

    def _get_obs(self) -> np.ndarray:
        head = self.snake[0]
        dr, dc = self.direction

        pos_frente  = (head[0] + dr,    head[1] + dc)
        pos_direita = (head[0] + dc,    head[1] - dr)
        pos_esq     = (head[0] - dc,    head[1] + dr)

        perigo_frente  = 1.0 if self._is_dangerous(pos_frente) else 0.0
        perigo_direita = 1.0 if self._is_dangerous(pos_direita) else 0.0
        perigo_esq     = 1.0 if self._is_dangerous(pos_esq) else 0.0

        dir_cima     = 1.0 if self.direction == (-1,  0) else 0.0
        dir_baixo    = 1.0 if self.direction == ( 1,  0) else 0.0
        dir_esquerda = 1.0 if self.direction == ( 0, -1) else 0.0
        dir_direita  = 1.0 if self.direction == ( 0,  1) else 0.0

        food_esq    = 1.0 if self.food[1] < head[1] else 0.0
        food_dir    = 1.0 if self.food[1] > head[1] else 0.0
        food_acima  = 1.0 if self.food[0] < head[0] else 0.0
        food_abaixo = 1.0 if self.food[0] > head[0] else 0.0

        obs = np.array([
            perigo_frente,   # 0
            perigo_direita,  # 1
            perigo_esq,      # 2
            dir_cima,        # 3
            dir_baixo,       # 4
            dir_esquerda,    # 5
            dir_direita,     # 6
            food_esq,        # 7
            food_dir,        # 8
            food_acima,      # 9
            food_abaixo,     # 10
        ], dtype=np.float32)

        return obs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Teste rápido do ambiente SnakeEnv")
    parser.add_argument("--episodes", type=int, default=10, help="Quantidade de episódios de teste")
    parser.add_argument("--grid-size", type=int, default=10, help="Tamanho da grade")
    parser.add_argument("--num-obstacles", type=int, default=5, help="Quantidade de obstáculos na grade")
    parser.add_argument("--seed", type=int, default=42, help="Semente do RNG")
    args = parser.parse_args()

    env = SnakeEnv(grid_size=args.grid_size, seed=args.seed, num_obstacles=args.num_obstacles)
    rng = np.random.RandomState(args.seed)

    pontuacoes = []
    passos_total = []

    print(f"Executando {args.episodes} episódios com política aleatória na grade {args.grid_size}×{args.grid_size}...")
    for ep in range(1, args.episodes + 1):
        obs = env.reset()
        done = False
        recompensa_acumulada = 0.0

        while not done:
            acao = rng.randint(0, 3)
            obs, reward, done, info = env.step(acao)
            recompensa_acumulada += reward

        pontuacoes.append(info["score"])
        passos_total.append(info["steps"])
        print(f"Episódio {ep:2d} | Pontuação: {info['score']} | Passos: {info['steps']} | "
              f"Recompensa: {recompensa_acumulada:.1f} | Truncado: {info['truncated']}")

    print("\n--- Estatísticas do Agente Aleatório ---")
    print(f"Pontuação média : {np.mean(pontuacoes):.2f} (máx: {np.max(pontuacoes)}, mín: {np.min(pontuacoes)})")
    print(f"Passos médios   : {np.mean(passos_total):.2f}")
    print("Teste concluído com sucesso sem erros!")
