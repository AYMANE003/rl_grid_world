import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class GridVisualizer:
    def __init__(self, env):
        self.env = env
        self.fig, self.ax = plt.subplots(figsize=(6, 6))
        self.agent_patch = None
        self.goal_patch = None
        self.texts = []
        self.heatmap = None # Imshow object
        
        # Setup the plot once
        self.ax.set_xlim(0, env.size)
        self.ax.set_ylim(0, env.size)
        self.ax.set_aspect('equal')
        self.ax.grid(True, color='lightgray', linestyle='-', linewidth=1)
        self.ax.set_xticks(np.arange(0, env.size + 1, 1))
        self.ax.set_yticks(np.arange(0, env.size + 1, 1))
        self.ax.set_xticklabels([])
        self.ax.set_yticklabels([])
        self.ax.tick_params(axis='both', which='both', length=0)
        
        # Initialize Heatmap (imshow)
        # We use a masked array initially to hide it
        self.heatmap = self.ax.imshow(np.zeros((env.size, env.size)), cmap='RdYlGn', interpolation='nearest', 
                                      origin='lower', alpha=0.5, vmin=0, vmax=1)
        
        # Draw static elements (Obstacles)
        for obs in env._obstacles:
            self.ax.text(obs[0] + 0.5, obs[1] + 0.5, '✖', fontsize=20, ha='center', va='center', color='darkred')
            rect = patches.Rectangle(obs, 1, 1, linewidth=0, facecolor='#ffe6e6', alpha=0.8)
            self.ax.add_patch(rect)
            
        # Draw Goal (Initial)
        target = env._target_location
        self.goal_text = self.ax.text(target[0] + 0.5, target[1] + 0.5, '★', fontsize=25, ha='center', va='center', color='gold')
        self.goal_bg = patches.Rectangle(target, 1, 1, linewidth=0, facecolor='#e6ffe6', alpha=0.8)
        self.ax.add_patch(self.goal_bg)
        
        # Initialize Agent patch
        agent_pos = env._agent_location
        self.agent_patch = patches.Circle((agent_pos[0] + 0.5, agent_pos[1] + 0.5), 0.3, linewidth=1, edgecolor='#0055ff', facecolor='#4d94ff')
        self.ax.add_patch(self.agent_patch)
        
        plt.ion() # Interactive mode
        plt.show()

    def render(self):
        # Update Agent Position
        agent_pos = self.env._agent_location
        self.agent_patch.center = (agent_pos[0] + 0.5, agent_pos[1] + 0.5)
        
        # Update Goal Position (if dynamic)
        target = self.env._target_location
        self.goal_text.set_position((target[0] + 0.5, target[1] + 0.5))
        self.goal_bg.set_xy(target)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def render_values(self, values):
        # Clear previous value texts
        for txt in self.texts:
            txt.remove()
        self.texts = []
        
        # Update Heatmap
        # Transpose values because imshow expects (row, col) which corresponds to (y, x) usually,
        # but we want x to be horizontal and y vertical. 
        # Our values are [x, y]. 
        # imshow with origin='lower' displays [0,0] at bottom-left.
        # So we need to pass values.T to match (y, x) structure for imshow.
        self.heatmap.set_data(values.T)
        
        # Normalize for consistent colors
        min_val = np.min(values)
        max_val = np.max(values)
        if max_val > min_val:
            self.heatmap.set_clim(vmin=min_val, vmax=max_val)
            self.heatmap.set_alpha(0.5)
        else:
            self.heatmap.set_alpha(0) # Hide if no values
        
        # Draw text values
        for x in range(self.env.size):
            for y in range(self.env.size):
                val = values[x, y]
                text = self.ax.text(x + 0.5, y + 0.5, f"{val:.1f}", fontsize=8, ha='center', va='center', color='black')
                self.texts.append(text)
        
        self.fig.canvas.draw()
        self.fig.canvas.flush_events()
        
    def close(self):
        plt.close(self.fig)
