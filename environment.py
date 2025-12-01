import gymnasium as gym
from gymnasium import spaces
import numpy as np

class GridWorldEnv(gym.Env):
    """
    Custom GridWorld Environment that follows gymnasium interface.
    """
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(self, render_mode=None, size=5):
        super().__init__()
        self.size = size
        self.window_size = 512  # The size of the PyGame window

        # Observations are dictionaries with the agent's and the target's location.
        # Each location is encoded as an element of {0, ..., `size`}^2, i.e. MultiDiscrete([size, size]).
        self.observation_space = spaces.Dict(
            {
                "agent": spaces.Box(0, size - 1, shape=(2,), dtype=int),
                "target": spaces.Box(0, size - 1, shape=(2,), dtype=int),
            }
        )

        # We have 4 actions, corresponding to "right", "up", "left", "down"
        self.action_space = spaces.Discrete(4)

        self._action_to_direction = {
            0: np.array([1, 0]),  # Right
            1: np.array([0, 1]),  # Up
            2: np.array([-1, 0]), # Left
            3: np.array([0, -1]), # Down
        }

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        # Fixed configuration for Static Environment
        self._target_location = np.array([size - 1, size - 1]) # Goal at bottom-right
        self._agent_start_pos = np.array([0, 0]) # Start at top-left (or bottom-left depending on coord system)
        self._agent_location = self._agent_start_pos.copy() # Initialize agent location
        
        # Define obstacles (fixed for static env)
        # Example for 5x5: (1,1) and (2,2)
        self._obstacles = [
            np.array([1, 1]),
            np.array([2, 2]),
            np.array([3, 1])
        ]

    def _get_obs(self):
        return {"agent": self._agent_location, "target": self._target_location}

    def _get_info(self):
        return {
            "distance": np.linalg.norm(
                self._agent_location - self._target_location, ord=1
            )
        }

    def reset(self, seed=None, options=None):
        # We need the following line to seed self.np_random
        super().reset(seed=seed)

        # Set agent to fixed start position
        self._agent_location = self._agent_start_pos.copy()

        observation = self._get_obs()
        info = self._get_info()

        return observation, info

    def step(self, action):
        # Map the action (element of {0,1,2,3}) to the direction we walk in
        direction = self._action_to_direction[action]
        
        # Determine the proposed new location
        proposed_location = self._agent_location + direction
        
        # Check if proposed location is valid (inside bounds and not an obstacle)
        # 1. Check bounds
        if (0 <= proposed_location[0] < self.size) and (0 <= proposed_location[1] < self.size):
            # 2. Check obstacles
            is_obstacle = False
            for obs in self._obstacles:
                if np.array_equal(proposed_location, obs):
                    is_obstacle = True
                    break
            
            if not is_obstacle:
                self._agent_location = proposed_location

        # An episode is done if the agent has reached the target
        terminated = np.array_equal(self._agent_location, self._target_location)
        
        # Reward function
        if terminated:
            reward = 100
        else:
            reward = -1 # Step cost

        observation = self._get_obs()
        info = self._get_info()

        return observation, reward, terminated, False, info

    def render(self):
        if self.render_mode == "human":
            # We will handle rendering in the main loop using utils.py
            # or we can implement a simple print here.
            pass
