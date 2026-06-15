import gymnasium as gym
import numpy as np

# Initialise the environment
env = gym.make("HalfCheetah-v5", render_mode="human")

# Define keyframes with associated timestep durations
K = 5  # Number of keyframes in the cycle
keyframes = [
    np.array([0.9370, -0.1033, -0.0515, -0.1377, 0.1581, 0.2877, 5.0000]),
    np.array([-0.5947, 0.3418, -0.2327, -0.7887, 0.4298, -0.1677, 5.0000]),
    np.array([0.0062, -0.5610, 0.5824, 0.1443, 0.6185, -0.3894, 5.0000]),
    np.array([-0.4202, 0.1166, -0.3316, -0.6600, -0.5134, -0.3626, 5.0000]),
    np.array([-0.8566, -1.0000, -0.0982, 0.5839, 0.1841, -0.2783, 5.0000])
]

# Reset the environment
observation, info = env.reset(seed=42)

keyframe_index = 0
remaining_steps = int(keyframes[keyframe_index][-1])

episode_reward = 0

while True:
    # Select action from the current keyframe
    action = keyframes[keyframe_index][:-1]

    # Take a step in the environment
    observation, reward, terminated, truncated, info = env.step(action)
    episode_reward += reward

    # Render the environment
    env.render()
    
    # Decrement the remaining steps for this keyframe
    remaining_steps -= 1

    # If the keyframe duration is completed, move to the next keyframe
    if remaining_steps == 0:
        keyframe_index = (keyframe_index + 1) % K  # Cycle through keyframes
        remaining_steps = int(keyframes[keyframe_index][-1])

    # If the episode has ended (time limit reached)
    if terminated or truncated:
        print(f"Episode ended. Total reward: {episode_reward}")
        episode_reward = 0
        observation, info = env.reset(seed=42)
        keyframe_index = 0
        remaining_steps = int(keyframes[keyframe_index][-1])

# Close the environment (good practice)
# env.close()