import numpy as np
import torch
from torch import nn
import os
from collections import namedtuple
import random # Useful for random seeds or future sampling
from torch.utils.data import Dataset, DataLoader

BOARD_SIZE = 11
INPUT_CHANNELS = 7
#sampel input
# all_transitions = [
#     Transition(state=tensor([...]), action=2),
#     Transition(state=tensor([...]), action=0),
#     Transition(state=tensor([...]), action=3),
# ]

# For each epoch, loop over all mini-batches
#   For each mini-batch:
#   run the model on the states
#   compare predictions to teacher actions
#   compute CrossEntropy loss
#    backpropagate
#    update model weights





# Maps the Battlesnake action string to the numerical index used by the model's output
# IMPORTANT: This order (0, 1, 2, 3) must match the expected output of your model.
ACTION_TO_INDEX = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3
}

# Data structure for one (State, Expert Action) pair
Transition = namedtuple('Transition', ('state', 'action'))

def state_to_tensor(state, board_size=BOARD_SIZE):
    """
    Convert from transitions.npy to tensor

    Using seven channels:
    0: Teacher head - [x, y]
    1: Teacher body - [[x, y], [x, y]]
    2: Enemy heads - [[x, y], [x, y]]
    3: Enemy_bodies - [[[x, y], [x, y]], [[x, y]]]
    4: Food - [[x, y], [x, y]]
    5: Hazard (0 since there are no hazards, but can be extended to include)
    6: In_danger - 1 if teacher is in danger (ie. near walls or near snakes), 0 otherwise
    """
    C = INPUT_CHANNELS
    grid = np.zeros((C, board_size, board_size), dtype=np.float32)
    
    # teacher_head
    x, y = state[0]
    grid[0, y, x] = 1.0
    
    # teacher_body
    for x, y in state[1]:
        grid[1, y, x] = 1.0
    
    # enemy_heads
    for x, y in state[2]:
        grid[2, y, x] = 1.0
    
    # enemy_body
    for body in state[3]:
        for x, y in body:
            grid[3, y, x] = 1.0
    
    # food
    for x, y in state[4]:
        grid[4, y, x] = 1.0
    
    # hazard
    grid[5, :, :] = state[5]
    
    # in_danger
    grid[6, :, :] = state[6]
    
    return grid

def load_expert_data(file_path):
    if not os.path.exists(file_path):
        print(f"FATAL ERROR: Expert data file not found at {file_path}")
        return []
    
    # Load the numpy array containing the list of Transition namedtuples
    try:
        all_transitions = np.load(file_path, allow_pickle=True).tolist()
    except Exception as e:
        print(f"Error loading {file_path}: {e}")
        return []

    print(f"Successfully loaded {len(all_transitions)} transitions from {file_path}")
    return all_transitions

#
# This is a Convolutional Neural Network (CNN) designed 

class BattlesnakeBC(nn.Module):
    def __init__(self, input_channels=7, board_size=11, output_actions=4):
        super(BattlesnakeBC, self).__init__()
        
        # Convolutional layers, chose cause faster training speed
        self.conv1 = nn.Conv2d(input_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        
        # Determine the size after convolutions to set up the linear layer
        final_size = 128 * board_size * board_size
        #Linear layer maps the final feature vector to 4 action logits
        self.head = nn.Linear(final_size, output_actions)

    def forward(self, x):
        # x shape: (Batch, C, H, W) 
        x = torch.relu(self.bn1(self.conv1(x)))
        x = torch.relu(self.bn2(self.conv2(x)))
        x = torch.relu(self.bn3(self.conv3(x)))
        
        # Flatten the feature maps into a vector for the linear layer
        x = x.view(x.size(0), -1) 
        
        # Output 4 logits (one for each action: Up, Down, Left, Right)
        return self.head(x)


#main logic

if __name__ == '__main__':
    # Hyperparameters
    N_EPOCHS = 20
    LEARNING_RATE = 0.0001
    BATCH_SIZE = 64
    BOARD_SIZE = 11

    # training, need this cause faster training
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    model = BattlesnakeBC(board_size=BOARD_SIZE).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    # Cross-Entropy Loss is perfect for Behavioral Cloning (a classification task)
    loss_fn = nn.CrossEntropyLoss()
    DATA_PATH = "../teacher_rollouts/transitions.npy"
    all_transitions = load_expert_data(DATA_PATH) 
    if not all_transitions:
        print("No data recieved")
        exit()
        
    for t in all_transitions:
        print(t)
    # state: stack all to one multi d array
    # states = [tuple(torch.tensor(x, dtype=torch.float32) for x in t[0]) for t in all_transitions]
    
    # states = [tuple(x.to(device) for x in s) for s in states]

    states_np = np.stack([state_to_tensor(t[0], 11) for t in all_transitions])
    print(states_np)
    # states = torch.stack([t.state.float() for t in all_transitions]).to(device)
    # action: samething

    states = torch.tensor(states_np, dtype=torch.float32).to(device)
    actions = torch.tensor([t[1] for t in all_transitions], dtype=torch.long).to(device)  
    # seperate data to smaller pieces
    dataset = torch.utils.data.TensorDataset(states, actions)
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)

    for epoch in range(N_EPOCHS):
        model.train()
        total_loss = 0
        for batch_states, batch_actions in dataloader:
            
            # zero intialize
            optimizer.zero_grad()
            # Get the predicted action logics
            predicted_logits = model(batch_states)
            # Calculate Cross-Entropy Loss
            loss = loss_fn(predicted_logits, batch_actions)
            
            # Learn
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item() * len(batch_states)
            
        avg_loss = total_loss / len(all_transitions)
        print(f"Epoch {epoch+1}/{N_EPOCHS}, Loss: {avg_loss:.4f}")
        
    # Save the Clone Model
    MODEL_SAVE_PATH = "../phase_data/bc_cloned_policy.pth"
    torch.save(model.state_dict(), MODEL_SAVE_PATH)
    
    print("\n" + "="*60)
    print(f"Phase 1 Complete. Behavior-cloned policy saved to {MODEL_SAVE_PATH}.")
    print("="*60)