import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch


# ====================== 修复后的 Actor 网络 ======================
class Actor(nn.Module):
    def __init__(self, state_dim, action_dim):
        super(Actor, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, action_dim)
        )
        self.softmax = nn.Softmax(dim=-1)

    def forward(self, x):
        x = self.fc(x)
        # 添加数值稳定性处理
        x = x - torch.max(x, dim=-1, keepdim=True)[0]
        return self.softmax(x)


# ====================== 修复后的 Critic 网络 ======================
class Critic(nn.Module):
    def __init__(self, state_dim):
        super(Critic, self).__init__()
        self.fc = nn.Sequential(
            nn.Linear(state_dim, 64),
            nn.Tanh(),
            nn.Linear(64, 128),
            nn.Tanh(),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.fc(x)


# ====================== 修复后的 Actor-Critic ======================
class ActorCritic:
    def __init__(self, state_dim, action_dim, lr=0.01, gamma=0.99):
        self.actor = Actor(state_dim, action_dim)
        self.critic = Critic(state_dim)
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)
        self.gamma = gamma
        self.memory = deque(maxlen=10000)
        self.batch_size = 128

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state).unsqueeze(0)
        with torch.no_grad():
            probs = self.actor(state_tensor).squeeze(0).cpu().numpy()

        # 确保概率分布有效
        probs = np.nan_to_num(probs, nan=0.0)
        probs = np.clip(probs, 1e-8, 1.0)  # 确保概率不为零
        probs_sum = probs.sum()
        if probs_sum <= 0:
            probs = np.ones_like(probs) / len(probs)  # 使用均匀分布
        else:
            probs = probs / probs_sum  # 重新归一化

        return np.random.choice(len(probs), p=probs)

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def update(self):
        if len(self.memory) < self.batch_size:
            return

        batch = random.sample(self.memory, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        states = torch.FloatTensor(np.array(states))
        actions = torch.LongTensor(actions)
        rewards = torch.FloatTensor(rewards)
        next_states = torch.FloatTensor(np.array(next_states))
        dones = torch.FloatTensor(dones)

        values = self.critic(states).squeeze()
        next_values = self.critic(next_states).squeeze().detach()
        targets = rewards + self.gamma * next_values * (1 - dones)

        # 添加数值稳定性处理
        targets = torch.clamp(targets, -10, 10)
        values = torch.clamp(values, -10, 10)

        critic_loss = nn.MSELoss()(values, targets)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)  # 梯度裁剪
        self.critic_optimizer.step()

        probs = self.actor(states)
        action_probs = probs.gather(1, actions.unsqueeze(1)).squeeze()
        advantages = (targets - values).detach()

        # 添加数值稳定性处理
        action_probs = torch.clamp(action_probs, 1e-8, 1.0)
        advantages = torch.clamp(advantages, -10, 10)

        actor_loss = -torch.mean(torch.log(action_probs) * advantages)

        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)  # 梯度裁剪
        self.actor_optimizer.step()


# ====================== 修复后的 SGAC ======================
class SGAC:
    def __init__(self, state_dim, action_dim,
                 lr=0.01, gamma=0.99,
                 epsilon_start=1.0, epsilon_end=0.01, epsilon_decay=0.995,
                 initial_nash_coef=0.8, min_nash_coef=0.1, nash_coef_decay=0.995,
                 game_update_interval=100):

        self.state_dim = state_dim
        self.action_dim = action_dim

        # 网络结构
        self.actor = ActorNetwork(state_dim, action_dim)
        self.critic = CriticNetwork(state_dim)
        self.target_critic = CriticNetwork(state_dim)
        self.target_critic.load_state_dict(self.critic.state_dict())

        # 优化器
        self.actor_optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.critic_optimizer = optim.Adam(self.critic.parameters(), lr=lr)

        # 训练参数
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.memory = deque(maxlen=10000)
        self.batch_size = 128

        # 博弈约束参数
        self.initial_nash_coef = initial_nash_coef
        self.min_nash_coef = min_nash_coef
        self.nash_coef_decay = nash_coef_decay
        self.nash_coef = initial_nash_coef

        # 博弈模块
        self.game = StaticGame(
            players=["Agent", "Opponent"],
            strategy_spaces=[list(range(action_dim)), [0, 1]],
            payoff_matrix=np.array([
                [[2., 1.], [-1., 0.5]],
                [[4., -3.], [-2., 1.5]]
            ])
        )
        self.nash_equilibrium = self.game.compute_nash_equilibrium()
        self.game_update_interval = game_update_interval

        # 状态追踪
        self.episode_count = 0
        self.current_entropy = 0

    def select_action(self, state):
        """
        ε-greedy + Nash均衡引导
        """
        if random.random() < self.epsilon:
            # 确保纳什均衡概率有效
            nash_probs = self.nash_equilibrium[0]
            nash_probs = np.nan_to_num(nash_probs, nan=0.0)
            nash_probs = np.clip(nash_probs, 1e-8, 1.0)  # 确保概率不为零
            nash_sum = nash_probs.sum()
            if nash_sum <= 0:
                nash_probs = np.ones(self.action_dim) / self.action_dim  # 使用均匀分布
            else:
                nash_probs = nash_probs / nash_sum  # 重新归一化
            return np.random.choice(self.action_dim, p=nash_probs)
        else:
            state_tensor = torch.FloatTensor(state)
            with torch.no_grad():
                logits = self.actor(state_tensor)
                # 数值稳定性处理
                logits = logits - torch.max(logits)
                probs = torch.softmax(logits, dim=0).cpu().numpy()
                probs = np.nan_to_num(probs, nan=0.0)
                probs = np.clip(probs, 1e-8, 1.0)  # 确保概率不为零
                probs_sum = probs.sum()
                if probs_sum <= 0:
                    probs = np.ones(self.action_dim) / self.action_dim  # 使用均匀分布
                else:
                    probs = probs / probs_sum  # 重新归一化
            return np.random.choice(len(probs), p=probs)

    def store_transition(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def update(self):
        if len(self.memory) < self.batch_size:
            return

        # 动态更新博弈
        if self.episode_count % self.game_update_interval == 0:
            self._update_game_matrix()
            self.nash_coef = min(self.initial_nash_coef, self.nash_coef * 1.2)

        batch = random.sample(self.memory, self.batch_size)
        states = torch.FloatTensor(np.array([exp[0] for exp in batch]))
        actions = torch.LongTensor([exp[1] for exp in batch])
        rewards = torch.FloatTensor([exp[2] for exp in batch])
        next_states = torch.FloatTensor(np.array([exp[3] for exp in batch]))
        dones = torch.FloatTensor([exp[4] for exp in batch])

        # ---- Critic 更新 ----
        with torch.no_grad():
            next_values = self.target_critic(next_states).squeeze()
            target_values = rewards + (1 - dones) * self.gamma * next_values
            target_values = torch.clamp(target_values, -10, 10)  # 限制值范围

        values = self.critic(states).squeeze()
        values = torch.clamp(values, -10, 10)  # 限制值范围
        critic_loss = nn.MSELoss()(values, target_values)

        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)  # 梯度裁剪
        self.critic_optimizer.step()

        # ---- Actor 更新 + 博弈约束 ----
        logits = self.actor(states)
        probs = torch.softmax(logits, dim=1)

        # 计算Advantage
        with torch.no_grad():
            advantages = target_values - values
            advantages = torch.clamp(advantages, -10, 10)  # 限制优势范围

        # 确保概率有效
        action_probs = probs.gather(1, actions.unsqueeze(1)).squeeze()
        action_probs = torch.clamp(action_probs, 1e-8, 1.0)  # 防止概率为0
        log_probs = torch.log(action_probs)

        policy_loss = -(log_probs * advantages.detach()).mean()

        # Nash约束损失
        probs_clipped = torch.clamp(probs, min=1e-8, max=1.0)
        nash_probs = torch.clamp(
            torch.FloatTensor(self.nash_equilibrium[0]),
            min=1e-8,
            max=1.0
        ).to(probs.device)

        kl_div = torch.sum(probs_clipped * (torch.log(probs_clipped) - torch.log(nash_probs)), dim=1).mean()
        entropy = -torch.sum(probs_clipped * torch.log(probs_clipped), dim=1).mean()
        normalized_kl = kl_div / (entropy.detach() + 1e-5)

        # 更新约束系数
        self.nash_coef = max(self.min_nash_coef, self.nash_coef * self.nash_coef_decay)

        total_loss = policy_loss + self.nash_coef * normalized_kl

        self.actor_optimizer.zero_grad()
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 0.5)
        self.actor_optimizer.step()

        # 更新目标 Critic
        if random.random() < 0.05:
            self.target_critic.load_state_dict(self.critic.state_dict())

        # 更新 ε
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        self.current_entropy = entropy.item()
        self.episode_count += 1

    def _update_game_matrix(self):
        recent_experiences = list(self.memory)[-1000:] if len(self.memory) > 1000 else list(self.memory)
        if not recent_experiences:
            return

        violation_rate = np.mean([exp[1] for exp in recent_experiences])
        avg_reward = np.mean([exp[2] for exp in recent_experiences])

        # 确保支付矩阵值有效
        self.game.payoff_matrix[1, 1, 1] = np.clip(1.5 + 1.2 * np.tanh(violation_rate * 3), -5, 5)
        self.game.payoff_matrix[0, 1, 1] = np.clip(-2.0 * (1 - avg_reward / 2.0), -5, 5)

        self.nash_equilibrium = self.game.compute_nash_equilibrium()


# ====================== Actor & Critic 网络 ======================
class ActorNetwork(nn.Module):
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


class CriticNetwork(nn.Module):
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


# ====================== 博弈模型 ======================
class StaticGame:
    def __init__(self, players, strategy_spaces, payoff_matrix):
        self.players = players
        self.strategy_spaces = strategy_spaces
        self.payoff_matrix = payoff_matrix.astype(np.float64)
        # 确保支付矩阵值有效
        self.payoff_matrix = np.clip(self.payoff_matrix, -10, 10)

    def compute_nash_equilibrium(self, iterations=2000, lr=0.2):
        n_players = len(self.players)
        strategies = [np.ones(len(space)) / len(space) for space in self.strategy_spaces]

        # 确保初始策略有效
        for i in range(n_players):
            strategies[i] = np.clip(strategies[i], 1e-8, 1.0)
            strategies[i] /= strategies[i].sum()

        for _ in range(iterations):
            for p in range(n_players):
                payoffs = self._compute_expected_payoffs(p, strategies)
                strategies[p] = strategies[p] * np.exp(lr * payoffs)
                # 确保策略有效
                strategies[p] = np.clip(strategies[p], 1e-8, 1.0)
                strategies[p] /= strategies[p].sum()

        # 最终归一化
        for i in range(n_players):
            strategies[i] = np.clip(strategies[i], 1e-8, 1.0)
            strategies[i] /= strategies[i].sum()

        return strategies

    def _compute_expected_payoffs(self, player_idx, strategies):
        payoffs = np.zeros(len(self.strategy_spaces[player_idx]))
        other_indices = [i for i in range(len(self.players)) if i != player_idx]

        mesh = np.array(np.meshgrid(*[range(len(s)) for s in self.strategy_spaces])).T.reshape(-1,
                                                                                               len(self.strategy_spaces))

        for indices in mesh:
            prob = 1.0
            for i in range(len(self.strategy_spaces)):
                prob *= strategies[i][indices[i]]

            if prob > 0:  # 只计算有概率的情况
                payoff = self.payoff_matrix[tuple(indices)][player_idx]
                payoffs[indices[player_idx]] += prob * payoff

        return payoffs


# ====================== 环境 ======================
class StrategicEnv:
    def __init__(self):
        self.state_dim = 10
        self.action_dim = 2
        self.payoff_matrix = np.array([
            [[2.0, 1.0], [-1.0, 0.5]],
            [[4.0, -3.0], [-2.0, 1.5]]
        ], dtype=np.float64)
        self.gov_strategy = [0.5, 0.5]

    def reset(self):
        return np.random.randn(self.state_dim)

    def step(self, action):
        gov_action = np.random.choice([0, 1], p=self.gov_strategy)
        reward = self.payoff_matrix[action][gov_action][0]
        self._update_gov_strategy(action)
        next_state = np.random.randn(self.state_dim)
        done = np.random.rand() < 0.01
        return next_state, reward, done, {}

    def _update_gov_strategy(self, corp_action):
        if corp_action == 1:
            self.gov_strategy[1] = min(0.8, self.gov_strategy[1] + 0.05)
            self.gov_strategy[0] = 1 - self.gov_strategy[1]
        else:
            self.gov_strategy[1] = max(0.2, self.gov_strategy[1] - 0.03)
            self.gov_strategy[0] = 1 - self.gov_strategy[1]


# ====================== 修复后的 REINFORCE ======================
class REINFORCE:
    def __init__(self, state_dim, action_dim, lr=0.1, gamma=0.99):
        self.actor = Actor(state_dim, action_dim)
        self.optimizer = optim.Adam(self.actor.parameters(), lr=lr)
        self.gamma = gamma
        self.memory = []

    def select_action(self, state):
        state_tensor = torch.FloatTensor(state)
        with torch.no_grad():
            probs = self.actor(state_tensor).cpu().numpy()

        # 确保概率分布有效
        probs = np.nan_to_num(probs, nan=0.0)
        probs = np.clip(probs, 1e-8, 1.0)  # 确保概率不为零
        probs_sum = probs.sum()
        if probs_sum <= 0:
            probs = np.ones(self.action_dim) / self.action_dim  # 使用均匀分布
        else:
            probs = probs / probs_sum  # 重新归一化

        return np.random.choice(len(probs), p=probs)

    def store_transition(self, state, action, reward):
        self.memory.append((state, action, reward))

    def update(self):
        if not self.memory:
            return

        # 计算折扣回报
        returns = []
        G = 0
        for reward in reversed([r for _, _, r in self.memory]):
            G = reward + self.gamma * G
            returns.insert(0, G)

        returns = torch.tensor(returns, dtype=torch.float32)

        # 避免除零错误
        if len(returns) > 1:
            # 标准化回报
            returns = (returns - returns.mean()) / (returns.std() + 1e-9)
        else:
            # 如果只有一个样本，直接使用原始值
            returns = returns - returns.mean()

        policy_loss = []
        for (state, action, _), G in zip(self.memory, returns):
            state_tensor = torch.FloatTensor(state)
            probs = self.actor(state_tensor)
            action_prob = probs[action]
            # 确保概率有效
            action_prob = torch.clamp(action_prob, 1e-8, 1.0)  # 防止概率为0
            log_prob = torch.log(action_prob)
            policy_loss.append(-log_prob * G)

        self.optimizer.zero_grad()
        loss = torch.stack(policy_loss).sum()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 1.0)  # 梯度裁剪
        self.optimizer.step()

        self.memory = []


# ====================== 训练函数 ======================
def train(agent, env, agent_type):
    rewards, action_counts = [], []
    for ep in range(1000):
        state = env.reset()
        done = False
        total_reward, actions = 0, []

        while not done:
            action = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)

            # 确保奖励值有效
            if np.isnan(reward) or np.isinf(reward):
                reward = 0.0

            # REINFORCE需要存储每个时间步的奖励
            if agent_type == 'reinforce':
                agent.store_transition(state, action, reward)
            else:
                agent.store_transition(state, action, reward, next_state, done)

            state = next_state
            total_reward += reward
            actions.append(action)

        # 确保总奖励有效
        if np.isnan(total_reward) or np.isinf(total_reward):
            total_reward = 0.0

        # 不同类型智能体的更新方式不同
        if agent_type == 'reinforce':
            agent.update()
        else:
            for _ in range(10):  # 其他算法多次更新
                agent.update()

        action_counts.append(np.mean(actions))
        rewards.append(total_reward)

        if (ep + 1) % 200 == 0:
            print(f"{agent_type.upper()} Episode {ep + 1}, Avg Reward: {np.mean(rewards[-100:]):.1f}")

    return rewards, action_counts


# ====================== 对比实验 ======================
if __name__ == "__main__":
    env = StrategicEnv()

    # 创建三种智能体
    ac_agent = ActorCritic(env.state_dim, env.action_dim)
    sg_agent = SGAC(state_dim=env.state_dim, action_dim=env.action_dim,
                    initial_nash_coef=0.8, game_update_interval=50)
    rf_agent = REINFORCE(env.state_dim, env.action_dim)

    # 训练三种智能体
    print("Training Actor-Critic...")
    ac_rewards, ac_actions = train(ac_agent, env, 'actor_critic')

    print("\nTraining SGAC...")
    sg_rewards, sg_actions = train(sg_agent, env, 'sgac')

    print("\nTraining REINFORCE...")
    rf_rewards, rf_actions = train(rf_agent, env, 'reinforce')

    # 绘制对比图
    plt.figure(figsize=(16, 9), dpi=120)

    # 奖励曲线
    plt.subplot(2, 1, 1)
    window = 50
    for label, data, color in [('SGAC', sg_rewards, 'blue'),
                               ('AC', ac_rewards, 'orange'),
                               ('REINFORCE', rf_rewards, 'red')]:
        smooth = pd.Series(data).rolling(window).mean()
        plt.plot(smooth, label=f'{label} (MA{window})', color=color, lw=2)
        plt.fill_between(range(len(data)),
                         smooth - pd.Series(data).rolling(window).std(),
                         smooth + pd.Series(data).rolling(window).std(),
                         alpha=0.1, color=color)
    plt.ylabel('Reward')
    plt.legend()
    plt.title('Training Comparison: SGAC vs Actor-Critic vs REINFORCE')

    # 违规率曲线
    plt.subplot(2, 1, 2)
    plt.plot(pd.Series(sg_actions).rolling(100).mean(),
             label='SGAC Violation Rate', color='blue')
    plt.plot(pd.Series(ac_actions).rolling(100).mean(),
             label='Actor-Critic Violation Rate', color='green')
    plt.plot(pd.Series(rf_actions).rolling(100).mean(),
             label='REINFORCE Violation Rate', color='red')
    plt.ylim(0, 1)
    plt.ylabel('Violation Probability')
    plt.legend()

    # # 策略稳定性（动作标准差）
    # plt.subplot(3, 1, 3)
    # plt.plot(pd.Series(sg_actions).rolling(50).std(),
    #          label='SGAC Action Std', color='blue')
    # plt.plot(pd.Series(ac_actions).rolling(50).std(),
    #          label='Actor-Critic Action Std', color='green')
    # plt.plot(pd.Series(rf_actions).rolling(50).std(),
    #          label='REINFORCE Action Std', color='red')
    # plt.ylabel('Action Standard Deviation')
    # plt.xlabel('Episode')
    # plt.legend()

    plt.tight_layout()
    plt.savefig('ac_sg_comparison.png', bbox_inches='tight')
    plt.show()