import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import torch
from rl01 import SGPPO  # 假设已集成博弈模块的PPO
from ppo_1 import *
from rl1DQN import *

# ====================== 改进后的环境设计 ======================
class StrategicEnv:
    """策略性环境：企业动作影响监管策略"""

    def __init__(self):
        self.state_dim = 10
        self.action_dim = 2
        # 初始博弈矩阵（企业策略x监管策略）
        self.payoff_matrix = np.array([
            [[2.0, 1.0], [-1.0, 0.5]],  # 企业合规时的收益
            [[4.0, -3.0], [-2.0, 1.5]]  # 企业违规时的收益
        ], dtype=np.float64)
        self.gov_strategy = [0.5, 0.5]  # 监管初始策略

    def reset(self):
        return np.random.randn(self.state_dim)

    def step(self, action):
        # 监管按当前策略选择动作
        gov_action = np.random.choice([0, 1], p=self.gov_strategy)
        # 从博弈矩阵获取奖励
        reward = self.payoff_matrix[action][gov_action][0]
        # 动态调整监管策略（模拟对手学习）
        self._update_gov_strategy(action)
        # 生成新状态
        next_state = np.random.randn(self.state_dim)
        done = np.random.rand() < 0.01  # 1%结束概率
        return next_state, reward, done, {}

    def _update_gov_strategy(self, corp_action):
        """监管策略根据企业历史动作调整"""
        if corp_action == 1:  # 企业违规时加强监管
            self.gov_strategy[1] = min(0.8, self.gov_strategy[1] + 0.05)
            self.gov_strategy[0] = 1 - self.gov_strategy[1]
        else:  # 企业合规时放松监管
            self.gov_strategy[1] = max(0.2, self.gov_strategy[1] - 0.03)
            self.gov_strategy[0] = 1 - self.gov_strategy[1]


# ====================== 增强训练参数 ======================
STATE_DIM = 10
ACTION_DIM = 2
MAX_EPISODES = 2000
BATCH_SIZE = 128
UPDATE_INTERVAL = 100


def train(agent, env, agent_type):
    rewards = []
    action_counts = []  # 记录动作分布
    for ep in range(MAX_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        actions = []

        while not done:
            action, log_prob = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            agent.store_transition(state, action, log_prob, reward, next_state, done)
            state = next_state
            total_reward += reward
            actions.append(action)

        # 记录动作分布
        action_counts.append(np.mean(actions))
        agent.update()
        rewards.append(total_reward)

        # 监控训练过程
        if (ep + 1) % 200 == 0:
            print(f"Episode {ep + 1}, Avg Reward: {np.mean(rewards[-100:]):.1f}")
    return rewards, action_counts





if __name__ == "__main__":
    env = StrategicEnv()

    # 训练SG-PPO
    sg_ppo = SGPPO(STATE_DIM, ACTION_DIM,
                   game_update_interval=UPDATE_INTERVAL,
                   kl_coef=0.3)
    sg_rewards, sg_actions = train(sg_ppo, env, 'sg_ppo')

    # 训练标准PPO
    ppo = PPO(STATE_DIM, ACTION_DIM)
    ppo_rewards, ppo_actions = train(ppo, env, 'ppo')

    # 训练DQN（新增部分）
    dqn = DQN(STATE_DIM, ACTION_DIM,
              lr=1e-3, gamma=0.99,
              epsilon_start=1.0, epsilon_end=0.01,
              epsilon_decay=0.995, batch_size=128,
              target_update=10)
    dqn_rewards, dqn_actions = train(dqn, env, 'dqn')

    # ====================== 可视化优化 ======================
    plt.figure(figsize=(14, 10), dpi=120)  # 调整画布大小

    # 奖励曲线（添加DQN数据）
    plt.subplot(2, 1, 1)
    window = 50
    for label, data in [('SG-PPO', sg_rewards),
                        ('PPO', ppo_rewards),
                        ('DQN', dqn_rewards)]:  # 新增DQN
        smooth = pd.Series(data).rolling(window).mean()
        plt.plot(smooth, label=f'{label} (MA{window})', lw=2)
        plt.fill_between(range(len(data)),
                         smooth - pd.Series(data).rolling(window).std(),
                         smooth + pd.Series(data).rolling(window).std(),
                         alpha=0.1)
    plt.ylabel('Reward')
    plt.legend()
    plt.title('Training Comparison: SG-PPO vs PPO vs DQN')  # 更新标题

    # 动作分布（添加DQN数据）
    plt.subplot(2, 1, 2)
    plt.plot(pd.Series(sg_actions).rolling(100).mean(),
             label='SG-PPO Violation Rate', color='blue')
    plt.plot(pd.Series(ppo_actions).rolling(100).mean(),
             label='PPO Violation Rate', color='red')
    plt.plot(pd.Series(dqn_actions).rolling(100).mean(),  # 新增DQN
             label='DQN Violation Rate', color='green')
    plt.ylim(0, 1)
    plt.xlabel('Episode')
    plt.ylabel('Violation Probability')
    plt.legend()

    plt.tight_layout()
    plt.savefig('enhanced_comparison.png', bbox_inches='tight')
    plt.show()


    # 输出统计结果（添加DQN数据）
    def analyze(data, name):
        last_half = data[len(data) // 2:]
        return f"{name}: Mean={np.mean(last_half):.2f} ± {np.std(last_half):.2f}"


    print("\n===== Final Performance =====")
    print(analyze(sg_rewards, 'SG-PPO'))
    print(analyze(ppo_rewards, 'PPO'))
    print(analyze(dqn_rewards, 'DQN'))  # 新增DQN

    print(f"\nViolation Rate (last 500 episodes):")
    print(f"SG-PPO: {np.mean(sg_actions[-500:]):.2%}")
    print(f"PPO:    {np.mean(ppo_actions[-500:]):.2%}")
    print(f"DQN:    {np.mean(dqn_actions[-500:]):.2%}")  # 新增DQN