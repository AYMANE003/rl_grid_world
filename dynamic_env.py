from environment import GridWorldEnv
import numpy as np
from gymnasium import spaces

class DynamicGridWorldEnv(GridWorldEnv):
    """
    Dynamic Environment handling two scenarios:
    - Scenario A: Goal changes position at start of episode.
    - Scenario B: Goal moves at every step (Chasing).
    """
    def __init__(self, render_mode=None, size=5, scenario='A'):
        super().__init__(render_mode=render_mode, size=size)
        self.scenario = scenario
        
        # For Scenario B, we might need a larger observation space if we were using Discrete,
        # but we are using Dict with Box, so it's the same structure.
        # However, the Q-Learning agent needs to know the state is 4D.

    def reset(self, seed=None, options=None):
        # Call super reset to set seed and agent start pos
        super().reset(seed=seed)
        
        # Randomize target location (Scenario A & B start random)
        while True:
            self._target_location = self.np_random.integers(0, self.size, size=2, dtype=int)
            
            # Ensure target is not on agent
            if np.array_equal(self._target_location, self._agent_location):
                continue
                
            # Ensure target is not on obstacle (if we keep obstacles)
            # For dynamic scenarios, usually we might remove obstacles or keep them.
            # Let's keep them but ensure goal doesn't spawn on them.
            is_obs = False
            for obs in self._obstacles:
                if np.array_equal(self._target_location, obs):
                    is_obs = True
                    break
            if not is_obs:
                break
        
        return self._get_obs(), self._get_info()

    def step(self, action):
        # 1. Agent moves (using parent logic)
        observation, reward, terminated, truncated, info = super().step(action)
        
        # If Scenario B (Chasing) and not terminated, move the goal
        if self.scenario == 'B' and not terminated:
            old_target = self._target_location.copy()
            
            # Try to move target to a random adjacent cell (Brownian motion)
            # or random jump? The prompt says "se déplace d'une case (aléatoirement)".
            # So adjacent move.
            
            attempts = 0
            while attempts < 10:
                move_idx = self.np_random.integers(0, 4)
                direction = self._action_to_direction[move_idx]
                proposed_target = old_target + direction
                
                # Check bounds
                if (0 <= proposed_target[0] < self.size) and (0 <= proposed_target[1] < self.size):
                    # Check obstacles
                    is_obs = False
                    for obs in self._obstacles:
                        if np.array_equal(proposed_target, obs):
                            is_obs = True
                            break
                    
                    # Check agent (don't move ONTO agent, unless that counts as being caught?)
                    # If goal moves onto agent, agent wins? Or goal escapes?
                    # Usually chasing means agent moves onto goal.
                    # Let's avoid moving onto agent for now to keep it simple, 
                    # or allow it and check termination.
                    
                    if not is_obs:
                        self._target_location = proposed_target
                        break
                attempts += 1
            
            # Update observation with new target
            observation = self._get_obs()
            
            # Check termination again (if goal moved onto agent - unlikely but possible)
            if np.array_equal(self._agent_location, self._target_location):
                terminated = True
                reward = 100
        
        return observation, reward, terminated, truncated, info
