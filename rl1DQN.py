# 新增DQN网络和算法类
from collections import deque

import random
import numpy as np
import torch
from torch import nn, optim


class DQNNetwork(nn.Module):
    """DQN网络结构"""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim)
        )

    def forward(self, x):
        return self.fc(x)


class DQN:
    """DQN算法实现（兼容现有接口）"""

    def __init__(self, state_dim, action_dim,
                 lr=1e-3, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01,
                 epsilon_decay=0.995, batch_size=128,
                 target_update=10):
        self.action_dim = action_dim
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update = target_update
        self.update_count = 0

        # 双网络结构
        self.model = DQNNetwork(state_dim, action_dim)
        self.target_model = DQNNetwork(state_dim, action_dim)
        self.target_model.load_state_dict(self.model.state_dict())

        # 优化器
        self.optimizer = optim.Adam(self.model.parameters(), lr=lr)

        # 经验池
        self.memory = deque(maxlen=10000)

    def select_action(self, state):
        """兼容接口返回(action, 0)格式"""
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            q_values = self.model(state_tensor)

        # Epsilon-greedy策略
        if np.random.rand() < self.epsilon:
            action = np.random.randint(self.action_dim)
        else:
            action = q_values.argmax().item()

        return action, 0.0  # 返回占位log_prob值

    def store_transition(self, *transition):
        """适配接口，过滤不需要的log_prob"""
        state, action, _, reward, next_state, done = transition
        self.memory.append((state, action, reward, next_state, done))

    def update(self):
        """DQN训练更新逻辑"""
        if len(self.memory) < self.batch_size:
            return

        # 从经验池采样
        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)

        # 转换为Tensor
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions).unsqueeze(1)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        # 计算当前Q值
        current_q = self.model(states).gather(1, actions).squeeze()

        # 计算目标Q值
        with torch.no_grad():
            next_q = self.target_model(next_states).max(1)[0]
            target_q = rewards + self.gamma * next_q * (1 - dones)

        # 计算损失
        loss = nn.MSELoss()(current_q, target_q)

        # 反向传播
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # 更新epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

        # 更新目标网络
        self.update_count += 1
        if self.update_count % self.target_update == 0:
            self.target_model.load_state_dict(self.model.state_dict())