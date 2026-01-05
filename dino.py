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
GAME_REGION = {'top': 250, 'left': 608, 'width': 550, 'height': 40}
GAME_OVER_REGION = {'top': 200, 'left': 760, 'width': 200, 'height': 25}
GAME_OVER_IMAGE_PATH = 'game_over.png'

# Settings and Constants
DEBUG = False                  # Set to False to hide all windows and boost FPS
pydirectinput.PAUSE = 0.0      # CRITICAL: Removes the default 0.1s delay
BUFFER_SIZE = 128000           # Larger buffer to remember more cactus encounters
BATCH_SIZE = 64                # 64 provides a more stable gradient than 256 for this task
LEARNING_RATE = 1e-4           # 0.0001 is much safer; prevents weight "explosion"
LEARNING_STARTS = 5000         # Let the buffer fill with some variety first (5k)
TOTAL_TIMESTEPS = 25000        # 10k is way too low; you'll see progress around 50k-100k (500k)
EXPLORATION_FINAL_EPS = 0.05   # Lower final exploration for more exploitation
EXPLORATION_FRACTION = 0.2     # Fraction of total timesteps for exploration decay
TARGET_UPDATE_INTERVAL = 1000  # More frequent target network updates

class DinoGame(gym.Env): # FIX 1: Inherit from gym.Env
    def __init__(self):
        super().__init__()
        self.observation_space = Box(low=0, high=255, shape=(84, 84, 1), dtype=np.uint8)
        self.action_space = Discrete(2)
        self.game_location = GAME_REGION
        self.done_location = GAME_OVER_REGION
        self.game_over_ref = cv2.imread(GAME_OVER_IMAGE_PATH)
        self.cap = mss.mss()
        self.monitor = GAME_REGION
        self.frame_count = 0

        # Only setup windows if DEBUG is on
        if DEBUG:
            cv2.namedWindow('Raw View')
            cv2.namedWindow('AI Vision')
            cv2.moveWindow('Raw View', 1750, 200)
            cv2.moveWindow('AI Vision', 1750, 300)

    def get_observation(self):
        self.frame_count += 1
        # 1. Capture Raw (Always needed)
        sct_img = self.cap.grab(self.monitor)
        game_raw = np.array(sct_img)[:, :, :3]
        
        # 2. Processing (Always needed)
        game_gray = cv2.cvtColor(game_raw, cv2.COLOR_BGR2GRAY)
        resized = cv2.resize(game_gray, (84, 84), interpolation=cv2.INTER_LINEAR)
        _, thresholded = cv2.threshold(resized, 150, 255, cv2.THRESH_BINARY_INV)
        
        # 3. Visualization (SKIPPED if DEBUG is False)
        if DEBUG and self.frame_count % 5 == 0:
            # We only do these heavy operations if we actually need to see them
            viewable_ai = cv2.resize(thresholded, (250, 250), interpolation=cv2.INTER_NEAREST)
            cv2.imshow('Raw View', game_raw)
            cv2.imshow('AI Vision', viewable_ai)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                self.close()

        return np.expand_dims(thresholded, axis=-1)

    def get_done(self):
        raw = self.cap.grab(self.done_location)
        game_over_img = np.array(raw)[:, :, :3]
        
        res = cv2.matchTemplate(game_over_img, self.game_over_ref, cv2.TM_CCOEFF_NORMED)
        threshold = 0.7
        loc = np.where(res >= threshold)
        return len(loc[0]) > 0
    
    def step(self, action):
            reward = 1.0  # Survival reward
            
            if action == 1:  # Jump
                pydirectinput.press('space')
                # Only penalize the ATTEMPT to jump, not the duration of the jump
                reward -= 0.8
            elif action == 2:  # Duck
                pydirectinput.press('down')
                # Ducking is usually safe, maybe a tiny penalty to prevent spam
                reward -= 0.1 

            observation = self.get_observation()
            terminated = self.get_done()
            
            if terminated:
                reward = -1000 # Keep the death penalty high
            
            return observation, reward, terminated, False, {}
    
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        
        # Handle the restart logic
        pydirectinput.press('space')
        time.sleep(0.2)
        
        while self.get_done():
            pydirectinput.press('space')
            time.sleep(0.05)
            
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

class SimpleSkipEnv(gym.Wrapper):
    def __init__(self, env, skip=4):
        super().__init__(env)
        self._skip = skip

    def step(self, action):
        total_reward = 0.0
        terminated = False
        truncated = False
        info = {}
        for _ in range(self._skip):
            obs, reward, terminated, truncated, info = self.env.step(action)
            total_reward += reward
            if terminated or truncated:
                break
        return obs, total_reward, terminated, truncated, info

    def reset(self, **kwargs):
        return self.env.reset(**kwargs)
    
if __name__ == "__main__":
    time.sleep(3)  # Time to switch to the game window

    # 1. Create and wrap the environment
    env = DinoGame()
    env = SimpleSkipEnv(env, skip=4)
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
            exploration_final_eps=EXPLORATION_FINAL_EPS,
            exploration_fraction=EXPLORATION_FRACTION,
            target_update_interval=TARGET_UPDATE_INTERVAL,
        )

    # 3. Train (THIS WAS MISSING)
    print("Starting training... Watch for 'Episode Reward' below.")
    callback = TrainLoggingCallback()
    
    # Use a higher number here. 10,000 is only about 2 minutes of gameplay.
    # Try 100,000 for a solid first training session.
    model.learn(total_timesteps=TOTAL_TIMESTEPS, callback=callback)

    # 4. Save
    model.save("dino_model_v1")
    print("Model saved.")