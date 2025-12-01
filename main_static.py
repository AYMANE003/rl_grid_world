import time
import matplotlib.pyplot as plt
from environment import GridWorldEnv
from utils import GridVisualizer
from agents import RandomAgent, BruteForceAgent, ValueIterationAgent, QLearningAgent

def run_episode(env, agent, visualizer=None, delay=0.1, max_steps=50, explore=True):
    obs, info = env.reset()
    done = False
    steps = 0
    total_reward = 0
    
    if visualizer:
        visualizer.render()
        time.sleep(delay)
        
    while not done and steps < max_steps:
        if isinstance(agent, QLearningAgent):
            action = agent.get_action(obs, explore=explore)
        else:
            action = agent.get_action(obs)
            
        next_obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated
        
        if isinstance(agent, QLearningAgent) and explore:
            agent.update(obs, action, reward, next_obs)
            
        obs = next_obs
        total_reward += reward
        steps += 1
        
        if visualizer:
            visualizer.render()
            # If it's a Q-Learning agent, also visualize the updating Q-values
            if isinstance(agent, QLearningAgent):
                visualizer.render_values(agent.get_max_q_values())
            time.sleep(delay)
            
    return total_reward, steps, done

def main():
    env = GridWorldEnv(render_mode="human", size=5)
    print("--- Phase 1: Static Environment ---")
    print("1. Random Agent")
    print("2. Brute Force Agent")
    print("3. Value Iteration Agent")
    print("4. Q-Learning Agent")
    
    choice = input("Select an agent (1-4): ")
    
    visualizer = GridVisualizer(env)
    
    if choice == '1':
        agent = RandomAgent(env)
        print("Running Random Agent...")
        for i in range(3):
            print(f"Episode {i+1}")
            run_episode(env, agent, visualizer, delay=0.2)
            time.sleep(1)
            
    elif choice == '2':
        agent = BruteForceAgent(env)
        print("Running Brute Force Agent (Random until done)...")
        attempt = 0
        while True:
            attempt += 1
            print(f"Attempt {attempt}")
            reward, steps, done = run_episode(env, agent, visualizer, delay=0.05, max_steps=20)
            if done and reward > 0: # Assuming positive reward means goal reached
                print(f"Success on attempt {attempt}!")
                break
            if attempt >= 20:
                print("Giving up after 20 attempts.")
                break
                
    elif choice == '3':
        agent = ValueIterationAgent(env)
        print("Training Value Iteration Agent...")
        agent.train()
        print("Training Complete. Visualizing Policy...")
        visualizer.render_values(agent.V)
        time.sleep(2)
        
        for i in range(3):
            print(f"Test Episode {i+1}")
            run_episode(env, agent, visualizer, delay=0.3)
            time.sleep(1)
            
    elif choice == '4':
        agent = QLearningAgent(env, epsilon=0.1) # Ensure epsilon is set
        print("Training Q-Learning Agent...")
        print("Visualizing training... (Close window to stop)")
        
        # Train WITH visualization
        for i in range(100):
            print(f"Training episode {i+1}/100")
            # We use a small delay to make it watchable but not too slow
            run_episode(env, agent, visualizer, delay=0.05, max_steps=50, explore=True)
            
        print("Training Complete.")
        time.sleep(1)
        
        print("Testing Trained Agent (Exploitation only)...")
        for i in range(3):
            print(f"Test Episode {i+1}")
            run_episode(env, agent, visualizer, delay=0.3, explore=False)
            time.sleep(1)
            
    visualizer.close()

if __name__ == "__main__":
    main()
