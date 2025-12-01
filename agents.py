import numpy as np

class RandomAgent:
    """
    Agent 1: Random Agent
    Chooses an action uniformly at random.
    """
    def __init__(self, env):
        self.env = env

    def get_action(self, observation):
        return self.env.action_space.sample()

class BruteForceAgent(RandomAgent):
    """
    Agent 2: Brute Force Agent
    Functionally identical to RandomAgent in terms of action selection,
    but conceptually represents an agent that tries repeatedly until success.
    """
    pass

class ValueIterationAgent:
    """
    Agent 3: Value Iteration Agent
    Solves the MDP using Dynamic Programming (Model-Based).
    """
    def __init__(self, env, gamma=0.9, theta=1e-6):
        self.env = env
        self.gamma = gamma
        self.theta = theta
        self.V = np.zeros((env.size, env.size))
        self.policy = np.zeros((env.size, env.size), dtype=int)

    def train(self):
        """
        Runs the Value Iteration algorithm to compute V* and pi*.
        """
        # 1. Compute V*
        while True:
            delta = 0
            for x in range(self.env.size):
                for y in range(self.env.size):
                    state = np.array([x, y])
                    
                    # Skip terminal states (Goal and Obstacles)
                    if np.array_equal(state, self.env._target_location):
                        continue
                    is_obs = False
                    for obs in self.env._obstacles:
                        if np.array_equal(state, obs):
                            is_obs = True
                            break
                    if is_obs:
                        continue

                    v = self.V[x, y]
                    
                    # Bellman Optimality Equation: V(s) = max_a sum_s' P(s'|s,a) [R + gamma * V(s')]
                    # In our deterministic grid: V(s) = max_a [R + gamma * V(s')]
                    q_values = []
                    for action in range(self.env.action_space.n):
                        # Simulate step (Model-Based)
                        direction = self.env._action_to_direction[action]
                        next_state = state + direction
                        
                        # Check bounds
                        if not ((0 <= next_state[0] < self.env.size) and (0 <= next_state[1] < self.env.size)):
                            next_state = state # Stay put if out of bounds
                        
                        # Check obstacles
                        for obs in self.env._obstacles:
                            if np.array_equal(next_state, obs):
                                next_state = state # Stay put (or crash? simplified: stay put)
                                break
                        
                        # Reward
                        if np.array_equal(next_state, self.env._target_location):
                            reward = 100
                        else:
                            reward = -1
                        
                        q_val = reward + self.gamma * self.V[next_state[0], next_state[1]]
                        q_values.append(q_val)
                    
                    self.V[x, y] = max(q_values)
                    delta = max(delta, abs(v - self.V[x, y]))
            
            if delta < self.theta:
                break
        
        # 2. Extract Policy pi*
        for x in range(self.env.size):
            for y in range(self.env.size):
                state = np.array([x, y])
                # Skip terminal states
                if np.array_equal(state, self.env._target_location): continue
                
                q_values = []
                for action in range(self.env.action_space.n):
                    direction = self.env._action_to_direction[action]
                    next_state = state + direction
                    
                    if not ((0 <= next_state[0] < self.env.size) and (0 <= next_state[1] < self.env.size)):
                        next_state = state
                    for obs in self.env._obstacles:
                        if np.array_equal(next_state, obs):
                            next_state = state
                            break
                    
                    if np.array_equal(next_state, self.env._target_location):
                        reward = 100
                    else:
                        reward = -1
                        
                    q_val = reward + self.gamma * self.V[next_state[0], next_state[1]]
                    q_values.append(q_val)
                
                best_action = np.argmax(q_values)
                self.policy[x, y] = best_action

    def get_action(self, observation):
        agent_loc = observation["agent"]
        return self.policy[agent_loc[0], agent_loc[1]]

class QLearningAgent:
    """
    Agent 4: Q-Learning Agent
    Learns Q(s,a) through exploration (Model-Free).
    """
    def __init__(self, env, alpha=0.1, gamma=0.9, epsilon=0.1, state_includes_target=False):
        self.env = env
        self.alpha = alpha
        self.gamma = gamma
        self.epsilon = epsilon
        self.state_includes_target = state_includes_target
        
        # Q-Table initialization
        if self.state_includes_target:
            # State: (ax, ay, tx, ty) -> Shape (Size, Size, Size, Size, Actions)
            self.q_table = np.zeros((env.size, env.size, env.size, env.size, env.action_space.n))
        else:
            # State: (ax, ay) -> Shape (Size, Size, Actions)
            self.q_table = np.zeros((env.size, env.size, env.action_space.n))

    def _get_state_tuple(self, observation):
        ax, ay = observation["agent"]
        if self.state_includes_target:
            tx, ty = observation["target"]
            return (ax, ay, tx, ty)
        else:
            return (ax, ay)

    def get_action(self, observation, explore=True):
        state = self._get_state_tuple(observation)
        
        if explore and np.random.rand() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return np.argmax(self.q_table[state])

    def update(self, state, action, reward, next_state):
        s = self._get_state_tuple(state)
        ns = self._get_state_tuple(next_state)
        
        current_q = self.q_table[s][action]
        max_next_q = np.max(self.q_table[ns])
        
        new_q = current_q + self.alpha * (reward + self.gamma * max_next_q - current_q)
        self.q_table[s][action] = new_q

    def get_max_q_values(self, target=None):
        """
        Returns the maximum Q-value for each state.
        Used for visualization.
        If state_includes_target is True, requires target position to slice the Q-table.
        """
        if self.state_includes_target:
            if target is None:
                # Default to target at (size-1, size-1) or return 0s
                return np.zeros((self.env.size, self.env.size))
            tx, ty = target
            return np.max(self.q_table[:, :, tx, ty, :], axis=2)
        else:
            return np.max(self.q_table, axis=2)


