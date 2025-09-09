import random
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from rl01 import SGPPO  # 假设已集成博弈模块的PPO
from ppo_1 import PPO
from rl1DQN import DQN  # 新增的DQN类


# ====================== 环境类（保持不变） ======================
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
        else:
            self.gov_strategy[1] = max(0.2, self.gov_strategy[1] - 0.03)
        self.gov_strategy[0] = 1 - self.gov_strategy[1]


# ====================== 通用训练函数 ======================
def train(agent, env, agent_type):
    rewards = []
    action_counts = []
    for ep in range(MAX_EPISODES):
        state = env.reset()
        done = False
        total_reward = 0
        actions = []

        while not done:
            action, _ = agent.select_action(state)
            next_state, reward, done, _ = env.step(action)
            # DQN需要特殊处理transition格式
            if isinstance(agent, DQN):
                agent.store_transition(state, action, 0, reward, next_state, done)
            else:
                agent.store_transition(state, action, 0, reward, next_state, done)
            state = next_state
            total_reward += reward
            actions.append(action)

        action_counts.append(np.mean(actions))
        agent.update()
        rewards.append(total_reward)

        if (ep + 1) % 200 == 0:
            print(f"[{agent_type}] Episode {ep+1}, Reward: {np.mean(rewards[-100:]):.1f}")
    return rewards, action_counts


# ====================== 主实验 ======================
if __name__ == "__main__":
    # 参数设置
    STATE_DIM = 10
    ACTION_DIM = 2
    MAX_EPISODES = 2000

    # 初始化环境
    env = StrategicEnv()

    # 初始化所有算法
    agents = {
        "SGPPO": SGPPO(STATE_DIM, ACTION_DIM, game_update_interval=100, kl_coef=0.5),
        "PPO": PPO(STATE_DIM, ACTION_DIM),
        "DQN": DQN(STATE_DIM, ACTION_DIM, epsilon_decay=0.998, target_update=15, epsilon_end=0.3)
    }

    # 训练所有算法
    results = {}
    for name, agent in agents.items():
        print(f"\n=== Training {name} ===")
        rewards, actions = train(agent, env, name)
        results[name] = (rewards, actions)

    # ====================== 可视化 ======================
    plt.figure(figsize=(14, 10), dpi=120)
    colors = {"SGPPO": "blue", "PPO": "red", "DQN": "green"}

    # 1. 奖励曲线（滑动平均）
    plt.subplot(2, 1, 1)
    for name, (rewards, _) in results.items():
        smooth = pd.Series(rewards).rolling(50).mean()
        plt.plot(smooth, label=f"{name}", color=colors[name], alpha=0.8)
        plt.fill_between(range(len(rewards)),
                         smooth - pd.Series(rewards).rolling(50).std(),
                         smooth + pd.Series(rewards).rolling(50).std(),
                         alpha=0.1, color=colors[name])
    plt.ylabel("Reward")
    plt.legend()
    plt.title("Performance Comparison: SGPPO vs PPO vs DQN")

    # 2. 违规率曲线
    plt.subplot(2, 1, 2)
    for name, (_, actions) in results.items():
        smooth = pd.Series(actions).rolling(100).mean()
        plt.plot(smooth, label=f"{name}", color=colors[name], alpha=0.8)
    plt.ylim(0, 1)
    plt.xlabel("Episode")
    plt.ylabel("Violation Rate")
    plt.legend()

    plt.tight_layout()
    plt.savefig("triple_comparison.png", bbox_inches="tight")
    plt.show()

    # ====================== 统计分析 ======================
    def analyze(data, name):
        last_quarter = data[len(data)//4 * 3:]
        return (f"{name:<6} | Reward: {np.mean(last_quarter):.2f} ± {np.std(last_quarter):.2f} | "
                f"Violation: {np.mean(last_quarter):.2%}")

    print("\n=== Final Performance (Last 500 Episodes) ===")
    for name in results:
        rewards, actions = results[name]
        print(analyze(rewards[-500:], name))