import os
import cv2
import mss
import time
import gymnasium as gym
from gymnasium.spaces import Box, Discrete
import numpy as np
import pydirectinput
from stable_baselines3 import DQN
from stable_baselines3.common.env_checker import check_env
from stable_baselines3.common.vec_env import DummyVecEnv, VecFrameStack
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

# ... (Keep your region constants here) ...
GAME_REGION = {'top': 220, 'left': 500, 'width': 560, 'height': 70}
GAME_OVER_REGION = {'top': 200, 'left': 760, 'width': 200, 'height': 25}
GAME_OVER_IMAGE_PATH = 'game_over.png'

# Constants
BUFFER_SIZE = 5000000    # Larger buffer to remember more cactus encounters
BATCH_SIZE = 64          # 64 provides a more stable gradient than 256 for this task
LEARNING_RATE = 1e-4     # 0.0001 is much safer; prevents weight "explosion"
LEARNING_STARTS = 5000  # Let the buffer fill with some variety first (5k)
TOTAL_TIMESTEPS = 50000 # 10k is way too low; you'll see progress around 50k-100k (500k)

class DinoGame(gym.Env): # FIX 1: Inherit from gym.Env
    def __init__(self):
        super().__init__()
        self.observation_space = Box(low=0, high=255, shape=(42, 42, 1), dtype=np.uint8)
        self.action_space = Discrete(3)
        self.game_location = GAME_REGION
        self.done_location = GAME_OVER_REGION
        self.game_over_ref = cv2.imread(GAME_OVER_IMAGE_PATH)
        self.cap = mss.mss()

    def get_observation(self):
        # 1. Capture and Grayscale
        raw = self.cap.grab(self.game_location)
        game_raw = np.array(raw)[:, :, :3]
        game_gray = cv2.cvtColor(game_raw, cv2.COLOR_BGR2GRAY)
        
        # 2. Resize to 84x84 (Crucial for the CNN Policy)
        # This reduces pixels from 44,400 down to 7,056
        resized = cv2.resize(game_gray, (42, 42), interpolation=cv2.INTER_AREA)
        
        # 3. Binary Threshold (High Contrast)
        # Anything light gray becomes white (0), anything dark becomes black (255)
        # This makes obstacles extremely "loud" to the AI
        _, thresholded = cv2.threshold(resized, 150, 255, cv2.THRESH_BINARY_INV)
        
        return np.expand_dims(thresholded, axis=-1)

    def get_done(self):
        raw = self.cap.grab(self.done_location)
        game_over_img = np.array(raw)[:, :, :3]
        
        res = cv2.matchTemplate(game_over_img, self.game_over_ref, cv2.TM_CCOEFF_NORMED)
        threshold = 0.8
        loc = np.where(res >= threshold)
        return len(loc[0]) > 0
    
    def step(self, action):
        if action == 1:
            pydirectinput.press('space')
        elif action == 2:
            # REMOVED: time.sleep(0.1) 
            # We use a quick tap to prevent the agent from being "blind"
            pydirectinput.press('down') 

        observation = self.get_observation()
        terminated = self.get_done()
        
        # Higher penalty to make death "sting" more
        reward = 1 if not terminated else -100

        return observation, reward, terminated, False, {}
        
        return observation, reward, terminated, truncated, info
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Handle the restart logic
        pydirectinput.press('space')
        time.sleep(0.2)
        
        while self.get_done():
            pydirectinput.press('space')
            time.sleep(0.1)
            
        return self.get_observation(), {} # Reset also returns info dict

    def close(self):
        cv2.destroyAllWindows()

class TrainLoggingCallback(BaseCallback):
    def __init__(self, verbose=0):
        super(TrainLoggingCallback, self).__init__(verbose)

    def _on_step(self) -> bool:
        # Check if an episode finished
        if 'episode' in self.locals['infos'][0]:
            reward = self.locals['infos'][0]['episode']['r']
            print(f"Episode Reward: {reward}")
        return True

if __name__ == "__main__":
    time.sleep(3)  # Time to switch to the game window

    # 1. Create and wrap the environment
    env = DinoGame()
    env = Monitor(env) 
    env = DummyVecEnv([lambda: env])
    env = VecFrameStack(env, n_stack=4)

    # 2. Define or Load the Model
    if os.path.exists("dino_model_v1.zip"):
        # You MUST re-assign the loaded model and pass the current env
        model = DQN.load("dino_model_v1", env=env)
        print("Loaded existing model.")
    else:
        model = DQN(
            "CnnPolicy", 
            env, 
            verbose=1, 
            buffer_size=BUFFER_SIZE, 
            learning_starts=LEARNING_STARTS,
            learning_rate=LEARNING_RATE, 
            batch_size=BATCH_SIZE,
            exploration_fraction=0.5 
        )

    # 3. Train (THIS WAS MISSING)
    print("Starting training... Watch for 'Episode Reward' below.")
    callback = TrainLoggingCallback()
    
    # Use a higher number here. 10,000 is only about 2 minutes of gameplay.
    # Try 100,000 for a solid first training session.
    model.learn(total_timesteps=200000, callback=callback)

    # 4. Save
    model.save("dino_model_v1")
    print("Model saved.")