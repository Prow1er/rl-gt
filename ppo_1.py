import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random


class PPO:
    """改进版PPO（与SG-PPO接口兼容）"""

    def __init__(self, state_dim, action_dim,
                 lr=3e-4, gamma=0.99,
                 clip_epsilon=0.2, entropy_coef=0.01,
                 batch_size=128, update_epochs=4):
        # 网络结构
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.value_net = ValueNetwork(state_dim)

        # 优化器
        self.optimizer = optim.Adam([
            {'params': self.policy.parameters()},
            {'params': self.value_net.parameters()}
        ], lr=lr)

        # 训练参数
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.update_epochs = update_epochs

        # 经验池
        self.memory = deque(maxlen=10000)

    def select_action(self, state):
        """与SG-PPO完全一致"""
        state_tensor = torch.FloatTensor(state)
        with torch.no_grad():
            action_probs = self.policy(state_tensor)
            dist = torch.distributions.Categorical(action_probs)
            action = dist.sample()
            log_prob = dist.log_prob(action)
        return action.item(), log_prob.item()

    def store_transition(self, *transition):
        self.memory.append(transition)

    def update(self):
        """改进的价值损失计算"""
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, old_log_probs, rewards, next_states, dones = zip(*batch)

        # Tensor转换
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        old_log_probs = torch.FloatTensor(old_log_probs)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        for _ in range(self.update_epochs):
            # 计算当前策略
            current_values = self.value_net(states).squeeze()
            current_probs = self.policy(states)
            dist = torch.distributions.Categorical(current_probs)
            new_log_probs = dist.log_prob(actions)
            entropy = dist.entropy().mean()

            # 计算优势（修正版）
            with torch.no_grad():
                next_values = self.value_net(next_states).squeeze()
            returns = []
            R = next_values[-1] * (1 - dones[-1])
            for t in reversed(range(len(rewards))):
                R = rewards[t] + self.gamma * R * (1 - dones[t])
                returns.insert(0, R)
            returns = torch.tensor(returns)
            advantages = returns - current_values.detach()

            # 策略损失
            ratio = torch.exp(new_log_probs - old_log_probs.detach())
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # 价值损失（MSE）
            value_loss = nn.MSELoss()(current_values, returns)

            # 总损失
            total_loss = policy_loss + value_loss - self.entropy_coef * entropy

            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
            self.optimizer.step()


class PolicyNetwork(nn.Module):
    """与SG-PPO相同结构"""

    def __init__(self, state_dim, action_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.fc(x)


class ValueNetwork(nn.Module):
    """与SG-PPO相同结构"""

    def __init__(self, state_dim):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.fc(x)