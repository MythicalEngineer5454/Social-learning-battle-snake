#BASIC Logic
#load nn weight from phase 1
# Training loop
#  -Turns it into a 7-channel matrix (your state)
        #-record the action
#  -Feeds it into a neural network 
#  -nn give backa an action
#  -Returns the action string
#  -Reinforces the model using rewards
# *when have enough actino stored, train to 
#output the improved weight and stuff

MODEL_LOAD_PATH = "../phase_data/bc_cloned_policy.pth"   # from Phase 1
MODEL_SAVE_PATH = "../phase_data/refined_policy.pth"     
TARGET_UPDATE = 500    
import numpy as np
import torch
from torch import nn
from collections import deque, namedtuple
import random
import copy
from Phase2_Helper import BattlesnakeBC   
from Phase2_Helper import ACTION_TO_INDEX 

Transition = namedtuple('Transition', ('state', 'action', 'reward', 'next_state', 'done'))
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
INDEX_TO_ACTION = ["up", "down", "left", "right"]

#store memory, can future replay to train, avoid collpase and focus on latest one
class ReplayMemory:

    def __init__(self, capacity: int):
        self.memory = deque([], maxlen=capacity)

    def push(self, *args):
# Save transition
        self.memory.append(Transition(*args))

    def sample(self, batch_size: int):
        return random.sample(self.memory, batch_size)

    def __len__(self):
        return len(self.memory)


class RLAgent:
    def __init__(
        self,
        board_size: int = 11,
        model_class=BattlesnakeBC,
        lr: float = 1e-4,
        gamma: float = 0.99, #Reward discount factor
        batch_size: int = 64, #Number of episde/state per training cycle, refer to replay  memory
        memory_size: int = 10000,
        #exploration vs expolitaion shit,  
        epsilon_start: float = 1.0, #complete randome at start
        epsilon_end: float = 0.05, # decay to minor random at end, most greedy move
        epsilon_decay: int = 5000,
    ):
        # Hyperparameters
        self.gamma = gamma
        self.batch_size = batch_size
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.steps_done = 0
        self.epsilon = epsilon_start

        # Networks (Main Q-Network and Target Q-Network)
        self.model = model_class(board_size=board_size).to(DEVICE)
        #For stable update thingy, if not unstable
        #Get  Q(s',a') of Q(s,a) ← reward + γ * max_a' Q(s',a')
        self.target_model = copy.deepcopy(self.model).to(DEVICE) #<- slow update copy, target network
        self.target_model.eval()

        # Get phase 1 data
        try:
            state_dict = torch.load(MODEL_LOAD_PATH, map_location=DEVICE)
            self.model.load_state_dict(state_dict)
            self.target_model.load_state_dict(state_dict)
            print(f"[RLAgent] Loaded Phase 1 weights from {MODEL_LOAD_PATH}")
        except FileNotFoundError:
            print(f"[RLAgent] WARNING: {MODEL_LOAD_PATH} not found, starting from scratch")


        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        self.loss_fn = nn.SmoothL1Loss()  # Huber loss

        # Replay memory
        self.memory = ReplayMemory(memory_size)

        # Per-episode tracking
        self.last_state = None
        self.last_action_idx = None
        self.last_length = None
        self.episode_reward = 0.0
        self.train_steps = 0

    def save_model(self, path: str = MODEL_SAVE_PATH):
        torch.save(self.model.state_dict(), path)
        print(f"[RLAgent] Saved refined policy to {path}")


    #initiliaztion code at start of each battlesnkae game

    def reset_episode(self):
        self.last_state = None
        self.last_action_idx = None
        self.last_length = None
        self.episode_reward = 0.0

    #Got the STATE!!!
    def _encode_state_from_json(self, game_state: dict) -> torch.Tensor:
        board = game_state["board"]
        you = game_state["you"]
        width = board["width"]
        height = board["height"]

        state = np.zeros((7, width, height), dtype=np.float32)

        # Channe 0 food
        for food in board["food"]:
            x, y = food["x"], food["y"]
            if 0 <= x < width and 0 <= y < height:
                state[0, x, y] = 1.0

        #get me
        my_id = you["id"]

        #head + body
        my_body = you["body"]  # list of segments: {"x":..,"y":..}
        if len(my_body) > 0:
            head = my_body[0]
            hx, hy = head["x"], head["y"]
            if 0 <= hx < width and 0 <= hy < height:
                state[1, hx, hy] = 1.0  # head

            for seg in my_body[1:]:
                x, y = seg["x"], seg["y"]
                if 0 <= x < width and 0 <= y < height:
                    state[2, x, y] = 1.0  # body

        #heads + bodies
        for snake in board["snakes"]:
            if snake["id"] == my_id: #no double count
                continue  

            body = snake["body"]
            if not body:
                continue

            # enemy head
            ehx, ehy = body[0]["x"], body[0]["y"]
            if 0 <= ehx < width and 0 <= ehy < height:
                state[3, ehx, ehy] = 1.0

            # enemy body 
            for seg in body[1:]:
                x, y = seg["x"], seg["y"]
                if 0 <= x < width and 0 <= y < height:
                    state[4, x, y] = 1.0

        # Health planes
        health = you["health"]  # 0..100
        health_norm = health / 100.0
        state[5].fill(health_norm)

        if health < 25:
            state[6].fill(1.0)

        return torch.from_numpy(state).float()

    #Decays epsilon over time (more training & less exploration)

    def _select_action(self, state_tensor: torch.Tensor) -> int:

        # Update decay stuff
        eps_threshold = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
            np.exp(-self.steps_done / self.epsilon_decay)
        self.steps_done += 1
        self.epsilon = eps_threshold

        if random.random() > eps_threshold:
            # Use q
            with torch.no_grad():
                q_values = self.model(state_tensor.unsqueeze(0).to(DEVICE))  # (1,4)
                action_idx = q_values.argmax(dim=1).item()
        else:
            # Use random
            action_idx = random.randrange(4)

        return action_idx

    
    #  Main call from /move 
    def get_move(self, game_state: dict) -> str:
        current_state = self._encode_state_from_json(game_state)
        you = game_state["you"] # -> u is the our snake
        current_length = len(you["body"])

        # If we have a previous state/action, learn from the transition
        if self.last_state is not None and self.last_action_idx is not None:
            # Reward shaping:
            # +5 for surviving to this new state
            reward = 5.0

            # +20 if we grew (length increased)
            if current_length > self.last_length:
                reward += 20.0

            done = False  # still alive if we are seeing a new /move
            next_state = current_state

            #PUSH TO LATER USE FOR REPLAY
            self._store_and_optimize(self.last_state, self.last_action_idx,
                                     reward, next_state, done)

            self.episode_reward += reward

        # Choose new action for the *current* state
        action_idx = self._select_action(current_state)
        self.last_state = current_state
        self.last_action_idx = action_idx
        self.last_length = current_length

        # Give the action final decision
        return INDEX_TO_ACTION[action_idx]


    #Called at /end for final death step
    def end_game(self, died: bool = True):

        if self.last_state is None or self.last_action_idx is None:
            # Game ended before we had any meaningful step
            self.reset_episode()
            return

        if died:
            reward = -50.0
            done = True
            next_state = self.last_state  # irrelevant for terminal, can reuse last_state

            self._store_and_optimize(self.last_state, self.last_action_idx,
                                     reward, next_state, done)

            self.episode_reward += reward

        # Ready for the next game
        self.reset_episode()

    # Internal helper: store + optimize 

    def _store_and_optimize(
        self,
        state: torch.Tensor,
        action_idx: int,
        reward: float,
        next_state: torch.Tensor,
        done: bool
    ):
        # Push into replay memory
        self.memory.push(
            state,
            torch.tensor([action_idx], dtype=torch.long),
            torch.tensor([reward], dtype=torch.float32),
            next_state,
            torch.tensor([done], dtype=torch.bool),
        )

        # Optimize Q-network if enough samples
        if len(self.memory) >= self.batch_size:
            self._optimize_model()
            self.train_steps += 1
            if self.train_steps % TARGET_UPDATE == 0:
                self.target_model.load_state_dict(self.model.state_dict())
                print(f"[RLAgent] Updated target network at step {self.train_steps}")

    def _optimize_model(self):
        #Got 64 replay memory
        transitions = self.memory.sample(self.batch_size)
        batch = Transition(*zip(*transitions))
        state_batch = torch.stack(batch.state).to(DEVICE)               
        action_batch = torch.cat(batch.action).to(DEVICE)                
        reward_batch = torch.cat(batch.reward).to(DEVICE)                
        done_batch = torch.cat(batch.done).to(DEVICE)                    
        
        non_final_mask = ~done_batch
        #get the non terminal next_state
        non_final_next_states = torch.stack(
            [s for s, d in zip(batch.next_state, done_batch) if not d]
        ).to(DEVICE)

        # actions taken's Q(s,a) 
        q_values = self.model(state_batch)                              
        #predict value for actual action
        state_action_values = q_values.gather(1, action_batch.unsqueeze(-1)).squeeze(1) 
        # V(s') = max_a' Q_target(s',a'), next target network
        next_state_values = torch.zeros(self.batch_size, device=DEVICE)
        with torch.no_grad():
            if non_final_next_states.size(0) > 0:
                target_q = self.target_model(non_final_next_states)      # (B_nf,4)
                next_state_values[non_final_mask] = target_q.max(1)[0]

        # Bellman target Qtarget​(s,a)=r+γ⋅V(s′)
        expected_state_action_values = reward_batch + self.gamma * next_state_values

        # Huber loss
        loss = self.loss_fn(state_action_values, expected_state_action_values)

        self.optimizer.zero_grad() # clear old gradients
        loss.backward() # compute new 
        self.optimizer.step()  # update weights