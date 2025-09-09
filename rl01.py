import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random


class StaticGame:
    """增强版静态博弈模型（支持动态收益矩阵）"""

    def __init__(self, players, strategy_spaces, payoff_matrix):
        self.players = players
        self.strategy_spaces = strategy_spaces
        self.payoff_matrix = payoff_matrix.astype(np.float64)

    def compute_nash_equilibrium(self, iterations=2000, lr=0.2):
        """改进的虚拟对局算法"""
        n_players = len(self.players)
        strategies = [np.ones(len(space)) / len(space) for space in self.strategy_spaces]

        for _ in range(iterations):
            best_responses = []
            for p in range(n_players):
                # 精确计算期望收益
                payoffs = self._compute_expected_payoffs(p, strategies)
                # 梯度上升方向
                strategies[p] = strategies[p] * np.exp(lr * payoffs)
                strategies[p] /= strategies[p].sum()

        return [s / s.sum() for s in strategies]

    def _compute_expected_payoffs(self, player_idx, strategies):
        """精确计算期望收益"""
        payoffs = np.zeros(len(self.strategy_spaces[player_idx]))
        other_indices = [i for i in range(len(self.players)) if i != player_idx]

        # 生成所有可能的策略组合索引
        mesh = np.array(np.meshgrid(*[range(len(s)) for s in self.strategy_spaces])).T.reshape(-1,
                                                                                               len(self.strategy_spaces))

        for indices in mesh:
            prob = 1.0
            for i in range(len(self.strategy_spaces)):
                prob *= strategies[i][indices[i]]

            payoff = self.payoff_matrix[tuple(indices)][player_idx]
            payoffs[indices[player_idx]] += prob * payoff

        return payoffs


class SGPPO:
    """增强版SG-PPO（支持动态博弈约束）"""

    def __init__(self, state_dim, action_dim,
                 lr=3e-4, gamma=0.99,
                 clip_epsilon=0.2, entropy_coef=0.01,
                 batch_size=128, update_epochs=4,
                 game_update_interval=100,
                 kl_coef=0.3):  # 新增KL系数参数
        # 网络结构
        self.policy = PolicyNetwork(state_dim, action_dim)
        self.value_net = ValueNetwork(state_dim)

        # 优化器
        self.optimizer = optim.Adam([
            {'params': self.policy.parameters()},
            {'params': self.value_net.parameters()}
        ], lr=lr)

        # 博弈模块
        self.game = StaticGame(
            players=["企业", "监管"],
            strategy_spaces=[[0, 1], [0, 1]],
            payoff_matrix=np.array([
                [[2., 1.], [-1., 0.5]],
                [[4., -3.], [-2., 1.5]]
            ])
        )
        self.nash_equilibrium = self.game.compute_nash_equilibrium()

        # 训练参数
        self.gamma = gamma
        self.clip_epsilon = clip_epsilon
        self.entropy_coef = entropy_coef
        self.batch_size = batch_size
        self.update_epochs = update_epochs
        self.game_update_interval = game_update_interval
        self.kl_coef = kl_coef

        # 经验池
        self.memory = deque(maxlen=10000)
        self.episode_count = 0

    def select_action(self, state):
        """动作选择（与PPO一致）"""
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
        """带博弈约束的更新核心"""
        if len(self.memory) < self.batch_size:
            return

        # 定期更新博弈模型
        if self.episode_count % self.game_update_interval == 0:
            self._update_game_matrix()

        # 从经验池采样
        batch = random.sample(self.memory, self.batch_size)
        states, actions, old_log_probs, rewards, next_states, dones = zip(*batch)

        # 转换为Tensor
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        old_log_probs = torch.FloatTensor(old_log_probs)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        # 多epoch更新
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

            # 博弈约束计算
            nash_probs = torch.FloatTensor(self.nash_equilibrium[0]).to(states.device)
            kl_div = torch.sum(
                nash_probs * (torch.log(nash_probs + 1e-10) - torch.log(current_probs + 1e-10)),
                dim=1
            ).mean()

            # 策略损失（新增KL项）
            ratio = torch.exp(new_log_probs - old_log_probs.detach())
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean() + self.kl_coef * kl_div

            # 价值损失（修正为MSE）
            value_loss = nn.MSELoss()(current_values, returns)

            # 总损失
            total_loss = policy_loss + value_loss - self.entropy_coef * entropy

            # 反向传播
            self.optimizer.zero_grad()
            total_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), 0.5)
            torch.nn.utils.clip_grad_norm_(self.value_net.parameters(), 0.5)
            self.optimizer.step()

        self.episode_count += 1

    def _update_game_matrix(self):
        """动态调整博弈矩阵（基于历史经验）"""
        # 计算违规率
        violation_rate = np.mean([a for _, a, *_ in self.memory])
        # 调整监管收益
        self.game.payoff_matrix[1, 1, 1] = 1.5 + 0.8 * violation_rate
        # 重新计算均衡
        self.nash_equilibrium = self.game.compute_nash_equilibrium()


class PolicyNetwork(nn.Module):
    """策略网络（与PPO结构一致）"""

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
    """价值网络（与PPO结构一致）"""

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