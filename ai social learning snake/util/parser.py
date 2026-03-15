import csv
import numpy as np
from collections import namedtuple
import ast  # for safely evaluating string representations of lists
import os

# Define the namedtuple
Transition = namedtuple("Transition", ("state", "action"))

# Parse a snake's CSV file into one .npy file
def parse_data(data_folder):
    transitions = []

    for file in os.listdir(data_folder):
        temp_filepath = os.path.join(data_folder, file)
        with open(temp_filepath, newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                teacher_head = ast.literal_eval(row["teacher_head"])
                teacher_body = ast.literal_eval(row["teacher_body"])
                enemy_heads = ast.literal_eval(row["enemy_heads"])
                enemy_bodies = ast.literal_eval(row["enemy_bodies"])
                food = ast.literal_eval(row["food"])
                hazard = int(row["hazard"])
                in_danger = int(row["in_danger"])
                action = int(row["action"])
                
                state = (teacher_head, teacher_body, enemy_heads, enemy_bodies, food, hazard, in_danger)
                
                transition = Transition(state=state, action=action)
                transitions.append(transition)

    # Convert to numpy array
    transitions_array = np.array(transitions, dtype=object)

    # Save as .npy
    np.save("teacher_rollouts/transitions.npy", transitions_array)