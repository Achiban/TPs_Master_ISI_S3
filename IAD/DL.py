
import numpy as np
import random
import matplotlib.pyplot as plt

# ==========================================
# 1. ENVIRONNEMENT GRIDWORLD
# ==========================================

class GridWorld:

    def __init__(self):
        self.rows = 2
        self.cols = 3
        self.start = 3
        self.goal = 2
        self.trap = 4

        self.actions = ['↑', '↓', '←', '→']
        self.reset()

    def reset(self):
        self.state = self.start
        return self.state

    def step(self, action):

        row = self.state // self.cols
        col = self.state % self.cols

        if action == '↑':
            row -= 1
        elif action == '↓':
            row += 1
        elif action == '←':
            col -= 1
        elif action == '→':
            col += 1

        if 0 <= row < 2 and 0 <= col < 3:
            next_state = row * 3 + col
        else:
            next_state = self.state

        self.state = next_state

        reward = 0
        done = False

        if next_state == self.goal:
            reward = 10
            done = True

        elif next_state == self.trap:
            reward = -5
            done = True

        return next_state, reward, done


# ==========================================
# 2. AGENT Q-LEARNING
# ==========================================

class QLearningAgent:

    def __init__(self, alpha=0.1, gamma=0.9, epsilon=0.1):

        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon

        self.actions = ['↑', '↓', '←', '→']
        self.Q = np.zeros((6, 4))

    def choose_action(self, state):

        if random.random() < self.epsilon:
            return random.randint(0, 3)

        return np.argmax(self.Q[state])

    def update(self, state, action, reward, next_state, done):

        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.Q[next_state])

        td_error = target - self.Q[state, action]

        self.Q[state, action] += self.alpha * td_error

        return target, td_error


# ==========================================
# 3. INITIALISATION
# ==========================================

random.seed(42)
np.random.seed(42)

env = GridWorld()

agent = QLearningAgent(
    alpha=0.1,
    gamma=0.9,
    epsilon=0.1
)


# ==========================================
# 4. ENTRAINEMENT : 10000 EPISODES
# ==========================================

episodes = 10000
rewards_history = []

for episode in range(episodes):

    state = env.reset()
    done = False
    total_reward = 0

    while not done:

        action = agent.choose_action(state)

        next_state, reward, done = env.step(
            agent.actions[action]
        )

        agent.update(
            state, action, reward, next_state, done
        )

        state = next_state
        total_reward += reward

    rewards_history.append(total_reward)


print("\nEntrainement termine !")


# ==========================================
# 5. QUESTION G : VALEURS Q FINALES
# ==========================================

print("\n========== QUESTION G ==========")

q1 = agent.Q[3, 0]
q2 = agent.Q[0, 3]
q3 = agent.Q[1, 3]

print("Q*(S3, ↑) =", round(q1, 3))
print("Q*(S0, →) =", round(q2, 3))
print("Q*(S1, →) =", round(q3, 3))


# ==========================================
# 6. QUESTION H : POLITIQUE OPTIMALE
# ==========================================

print("\n========== QUESTION H ==========")

actions = ['↑', '↓', '←', '→']
politique = []

for state in range(6):

    if state == 2:
        politique.append("BUT")

    elif state == 4:
        politique.append("PIEGE")

    else:
        best_action = np.argmax(agent.Q[state])
        politique.append(actions[best_action])

for i in range(2):
    print(politique[i*3:(i+1)*3])


# Visualisation de la politique

fig, ax = plt.subplots(figsize=(8, 5))

ax.set_xlim(0, 3)
ax.set_ylim(0, 2)

ax.set_xticks(range(4))
ax.set_yticks(range(3))

ax.grid(True, linewidth=2)

for state in range(6):

    row = state // 3
    col = state % 3

    ax.text(
        col + 0.5,
        1.5 - row,
        f"S{state}\n{politique[state]}",
        ha="center",
        va="center",
        fontsize=13,
        fontweight="bold"
    )

ax.set_title("Politique optimale Q-Learning")
ax.set_xticklabels([])
ax.set_yticklabels([])

plt.show()


# ==========================================
# 7. QUESTION I : COMPARAISON BELLMAN
# ==========================================

print("\n========== QUESTION I ==========")

bellman = np.array([8.1, 9.0, 10.0])
q_learning = np.array([q1, q2, q3])

noms = ["Q(S3, ↑)", "Q(S0, →)", "Q(S1, →)"]

for i in range(3):

    erreur = abs(q_learning[i] - bellman[i])

    print("\n", noms[i])
    print("Q-Learning :", round(q_learning[i], 3))
    print("Bellman :", bellman[i])
    print("Erreur :", round(erreur, 3))


# Graphique comparatif

x = np.arange(3)
width = 0.35

plt.figure(figsize=(9, 5))

plt.bar(x - width/2, q_learning, width,
        label="Q-Learning")

plt.bar(x + width/2, bellman, width,
        label="Bellman")

plt.xticks(x, noms)
plt.ylabel("Valeurs Q")
plt.title("Comparaison Q-Learning et Bellman")
plt.legend()
plt.grid(axis="y")

plt.show()


# ==========================================
# 8. COURBE D'APPRENTISSAGE
# ==========================================

plt.figure(figsize=(10, 5))

plt.plot(rewards_history)

plt.title("Courbe d'apprentissage Q-Learning")
plt.xlabel("Episodes")
plt.ylabel("Recompense totale")
plt.grid()

plt.show()


# ==========================================
# 9. TABLE Q FINALE
# ==========================================

print("\n========== TABLE Q FINALE ==========")

print("       ↑       ↓       ←       →")

for s in range(6):
    print(
        f"S{s} :",
        " ".join(f"{v:8.3f}" for v in agent.Q[s])
    )


# ==========================================
# 10. CONCLUSION
# ==========================================

print("\n========== CONCLUSION ==========")

print("Chemin optimal : S3 -> S0 -> S1 -> S2")
print("Le Q-Learning apprend a eviter le piege S4.")
