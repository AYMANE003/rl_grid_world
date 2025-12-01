import time
import matplotlib.pyplot as plt
from dynamic_env import DynamicGridWorldEnv
from utils import GridVisualizer
from agents import QLearningAgent

def run_episode(env, agent, visualizer=None, delay=0.1, max_steps=50, explore=True):
    obs, info = env.reset()
    done = False
    steps = 0
    total_reward = 0
    
    if visualizer:
        visualizer.render()
        time.sleep(delay)
        
    while not done and steps < max_steps:
        action = agent.get_action(obs, explore=explore)
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        if explore:
            agent.update(obs, action, reward, next_obs)
            
        obs = next_obs
        total_reward += reward
        steps += 1
        
        if visualizer:
            visualizer.render()
            time.sleep(delay)
            
    return total_reward, steps, done

def main():
    print("--- Phase 2: Dynamic Environment ---")
    print("A. Scenario A: Goal changes at start of episode")
    print("B. Scenario B: Goal moves every step (Chasing)")
    
    choice = input("Select a scenario (A/B): ").upper()
    
    if choice not in ['A', 'B']:
        print("Invalid choice. Defaulting to A.")
        choice = 'A'
        
    env = DynamicGridWorldEnv(render_mode="human", size=5, scenario=choice)
    visualizer = GridVisualizer(env)
    
    # Initialize Q-Learning Agent with 4D state support
    # We need more episodes because state space is 625 instead of 25.
    episodes = 2000 if choice == 'A' else 3000
    agent = QLearningAgent(env, alpha=0.1, gamma=0.9, epsilon=0.1, state_includes_target=True)
    
    print(f"Training Q-Learning Agent for {episodes} episodes...")
    
    # Train
    for i in range(episodes):
        if i % 100 == 0: print(f"Training episode {i}...")
        run_episode(env, agent, visualizer=None, max_steps=50, explore=True)
        
    print("Training Complete. Visualizing...")
    
    # Test
    for i in range(5):
        print(f"Test Episode {i+1}")
        # For visualization of values, we need to pass the current target
        # But target changes!
        # We can update the value map inside the loop if we want, 
        # but run_episode doesn't support it easily.
        # Let's just run the episode and visualize the agent.
        
        # Custom run loop for test to show values
        obs, info = env.reset()
        done = False
        steps = 0
        
        visualizer.render()
        visualizer.render_values(agent.get_max_q_values(obs["target"]))
        time.sleep(0.5)
        
        while not done and steps < 50:
            action = agent.get_action(obs, explore=False)
            next_obs, reward, terminated, truncated, info = env.step(action)
            done = terminated or truncated
            obs = next_obs
            steps += 1
            
            visualizer.render()
            # Update values for new target position (crucial for Scenario B)
            visualizer.render_values(agent.get_max_q_values(obs["target"]))
            time.sleep(0.2)
            
        time.sleep(1)
            
    visualizer.close()

if __name__ == "__main__":
    main()
