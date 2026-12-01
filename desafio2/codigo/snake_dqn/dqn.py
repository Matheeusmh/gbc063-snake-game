
import os
import random
from collections import deque
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

class ReplayBuffer:

    def __init__(self, capacity: int = 100_000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action: int, reward: float, next_state, done_terminal: bool):
        self.buffer.append((
            np.array(state, dtype=np.float32),
            int(action),
            float(reward),
            np.array(next_state, dtype=np.float32),
            bool(done_terminal),
        ))

    def sample(self, batch_size: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        states_t      = torch.tensor(np.array(states), dtype=torch.float32)
        actions_t     = torch.tensor(actions, dtype=torch.int64).unsqueeze(1)
        rewards_t     = torch.tensor(rewards, dtype=torch.float32).unsqueeze(1)
        next_states_t = torch.tensor(np.array(next_states), dtype=torch.float32)
        dones_t       = torch.tensor(dones, dtype=torch.float32).unsqueeze(1)

        return states_t, actions_t, rewards_t, next_states_t, dones_t

    def __len__(self) -> int:
        return len(self.buffer)

class DQNNetwork(nn.Module):

    def __init__(self, input_size: int = 11, hidden_size: int = 256, output_size: int = 3):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.fc2 = nn.Linear(hidden_size, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.fc1(x))
        return self.fc2(x)

class DQNAgent:
    def __init__(
        self,
        state_size: int = 11,
        action_size: int = 3,
        hidden_size: int = 256,
        lr: float = 1e-3,
        gamma: float = 0.95,
        batch_size: int = 64,

        buffer_capacity: int = 100_000,
        target_update: int = 500,
        eps_start: float = 1.0,
        eps_min: float = 0.01,
        eps_decay: float = 0.995,
        double_dqn: bool = False,
        warmup: int = 1000,
        device: Optional[torch.device] = None,
        **kwargs,
    ):
        state_size = kwargs.get("state_dim", state_size)
        action_size = kwargs.get("n_actions", action_size)
        target_update = kwargs.get("target_update_freq", target_update)
        eps_start = kwargs.get("epsilon", eps_start)
        eps_min = kwargs.get("epsilon_min", eps_min)
        eps_decay = kwargs.get("epsilon_decay", eps_decay)
        double_dqn = kwargs.get("double", double_dqn)

        self.state_size = state_size
        self.action_size = action_size
        self.hidden_size = hidden_size
        self.lr = lr
        self.gamma = gamma
        self.batch_size = batch_size
        self.target_update = target_update
        self.eps_min = eps_min
        self.eps_decay = eps_decay
        self.double_dqn = double_dqn
        self.warmup = warmup

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.policy_net = DQNNetwork(state_size, hidden_size, action_size).to(self.device)
        self.target_net = DQNNetwork(state_size, hidden_size, action_size).to(self.device)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()  # Rede alvo sempre em modo de avaliação

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=self.lr)

        self.memory = ReplayBuffer(capacity=buffer_capacity)

        self.epsilon = eps_start
        self.steps_done = 0
        self.losses = []

    def select_action(self, state: np.ndarray, training: bool = True) -> int:
        if training and (random.random() < self.epsilon):
            return random.randint(0, self.action_size - 1)

        state_tensor = torch.tensor(state, dtype=torch.float32, device=self.device).unsqueeze(0)
        self.policy_net.eval()
        with torch.no_grad():
            q_values = self.policy_net(state_tensor)
        self.policy_net.train()

        return int(torch.argmax(q_values, dim=1).item())

    def push_transition(self, state, action: int, reward: float, next_state, done_terminal: bool):
        self.memory.push(state, action, reward, next_state, done_terminal)

    def update(self) -> Optional[float]:
        if len(self.memory) < self.warmup:
            return None

        states, actions, rewards, next_states, dones = self.memory.sample(self.batch_size)
        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        q_predicted = self.policy_net(states).gather(1, actions)

        with torch.no_grad():
            if self.double_dqn:
                best_actions = self.policy_net(next_states).argmax(dim=1, keepdim=True)
                q_next = self.target_net(next_states).gather(1, best_actions)
            else:
                q_next = self.target_net(next_states).max(dim=1, keepdim=True)[0]

            q_target = rewards + self.gamma * (1.0 - dones) * q_next

        loss = F.smooth_l1_loss(q_predicted, q_target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=10.0)
        self.optimizer.step()

        self.steps_done += 1
        if self.steps_done % self.target_update == 0:
            self.target_net.load_state_dict(self.policy_net.state_dict())

        loss_val = float(loss.item())
        self.losses.append(loss_val)
        return loss_val

    def decay_epsilon(self):
        self.epsilon = max(self.eps_min, self.epsilon * self.eps_decay)

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) if os.path.dirname(path) else ".", exist_ok=True)
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "epsilon": self.epsilon,
            "steps_done": self.steps_done,
        }, path)

    def load(self, path: str):
        checkpoint = torch.load(path, map_location=self.device)
        if isinstance(checkpoint, dict) and "policy_net" in checkpoint:
            self.policy_net.load_state_dict(checkpoint["policy_net"])
            self.epsilon = checkpoint.get("epsilon", self.epsilon)
            self.steps_done = checkpoint.get("steps_done", self.steps_done)
        else:
            self.policy_net.load_state_dict(checkpoint)

        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
