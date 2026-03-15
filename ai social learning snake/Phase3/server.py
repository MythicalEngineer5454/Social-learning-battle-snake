# server/agent.py

import os
import json
from typing import Dict, Any, List

from flask import Flask, request, jsonify
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim

from helper import BattlesnakeBC          # your CNN model
from social_adaptation import SocialAdapter
 


BOARD_SIZE = 11          
INPUT_CHANNELS = 7       

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

RL_WEIGHTS_PATH = "../phase_data/refined_policy.pth"
TEACHER_WEIGHTS = [
    "../phase_data/bc_cloned_policy.pth",
]

BETA = 0.2               # social learning rate 

# Dummy teacher scores for now (you can update over time)
GLOBAL_TEACHER_SCORES: List[float] = [1.0]

# Model loading
def load_model(weights_path: str) -> BattlesnakeBC:
    model = BattlesnakeBC(input_channels=INPUT_CHANNELS, board_size=BOARD_SIZE)
    state_dict = torch.load(weights_path, map_location=DEVICE)
    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()
    return model


print("[Agent] Loading RL model...")
rl_model = load_model(RL_WEIGHTS_PATH)

print("[Agent] Loading teacher models...")
teacher_models = [load_model(p) for p in TEACHER_WEIGHTS]

social_adapter = SocialAdapter(
    rl_model=rl_model,
    teacher_models=teacher_models,
    beta=BETA,
    device=DEVICE,
)

# Optimizer for RL model 
optimizer = optim.Adam(rl_model.parameters(), lr=1e-4)

# Per-game state buffer, log all states seen in the game for a batch update at /end
GAME_STATES: List[np.ndarray] = []



def make_state(game_json: Dict[str, Any]) -> np.ndarray:
    #Convert Battlesnake JSON into a 7-channel (C, H, W) numpy array.

    board = game_json["board"]
    you = game_json["you"]

    w = board["width"]
    h = board["height"]
    C = INPUT_CHANNELS  # should be 7

    state = np.zeros((C, h, w), dtype=np.float32)

    # 0:  head
    hx, hy = you["head"]["x"], you["head"]["y"]
    if 0 <= hx < w and 0 <= hy < h:
        state[0, hy, hx] = 1.0

    # 1:  body (excluding head)
    your_body = you["body"]
    for segment in your_body[1:]:  # skip head
        x, y = segment["x"], segment["y"]
        if 0 <= x < w and 0 <= y < h:
            state[1, y, x] = 1.0

    # 2 & 3: enemy heads / bodies
    for s in board["snakes"]:
        if s["id"] == you["id"]:
            continue  # skip self

        # enemy head
        ex, ey = s["head"]["x"], s["head"]["y"]
        if 0 <= ex < w and 0 <= ey < h:
            state[2, ey, ex] = 1.0

        # enemy body
        for segment in s["body"]:
            x, y = segment["x"], segment["y"]
            if 0 <= x < w and 0 <= y < h:
                state[3, y, x] = 1.0

    # 4: food
    for f in board.get("food", []):
        x, y = f["x"], f["y"]
        if 0 <= x < w and 0 <= y < h:
            state[4, y, x] = 1.0

    # 5: hazards (Battlesnake Royale etc.)
    for hz in board.get("hazards", []):
        x, y = hz["x"], hz["y"]
        if 0 <= x < w and 0 <= y < h:
            state[5, y, x] = 1.0

    # 6: danger zone (one-step kill zone around enemy heads)
    for s in board["snakes"]:
        if s["id"] == you["id"]:
            continue

        ex, ey = s["head"]["x"], s["head"]["y"]
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nx, ny = ex + dx, ey + dy
            if 0 <= nx < w and 0 <= ny < h:
                state[6, ny, nx] = 1.0

    # state is already (C, H, W)
    return state


# Action mapping


INT_TO_MOVE = {
    0: "up",
    1: "down",
    2: "left",
    3: "right",
}


def choose_move(game_state: Dict[str, Any]) -> str:

    #Use Phase 3 blended policy to choose a move string.

    state_np = make_state(game_state)

    # Log state for Phase 3 update at end of game
    GAME_STATES.append(state_np.astype(np.float32))

    # test score, need to replace with actual one 
    #update: basicly use phase 1 at this point,no need this shit anymore
    teacher_weights = social_adapter.make_teacher_weights(GLOBAL_TEACHER_SCORES)

    action_idx = social_adapter.select_action(
        state_np=state_np,
        teacher_weights=teacher_weights,
        greedy=True,
    )

    return INT_TO_MOVE.get(action_idx, "up")   # default to up 





# Flask stuff
app = Flask(__name__)


@app.get("/")
def index() -> Any:
    """
    Simple health / info endpoint.
    """
    return jsonify({
        "apiversion": "1",
        "author": "group-92",
        "version": "phase3-social",
        "color": "#00FF00",
        "head": "beluga",
        "tail": "bolt",
    })


@app.post("/start")
def start() -> Any:
    """
    Called at the beginning of each game.
    """
    game_data = request.get_json()
    print("[START]", json.dumps(game_data, indent=2))

    # Clear any leftover 
    GAME_STATES.clear()

    return "ok"


@app.post("/move")
def move() -> Any:
    """
    Called for every turn.
    """
    game_data = request.get_json()

    move_str = choose_move(game_data)

    print(f"[MOVE] Choosing: {move_str}")
    return jsonify({"move": move_str})


@app.post("/end")
def end() -> Any:

    game_data = request.get_json()
    print("[END]", json.dumps(game_data, indent=2))

    # maybe be like something: update GLOBAL_TEACHER_SCORES based on game outcome

    # end-of-game social update + autosave ----
    if len(GAME_STATES) > 0:
        states_batch = np.stack(GAME_STATES, axis=0)  # (N, C, H, W)
        states_tensor = torch.from_numpy(states_batch).to(DEVICE)

        # Build teacher weights (currently from GLOBAL_TEACHER_SCORES)
        teacher_weights = social_adapter.make_teacher_weights(GLOBAL_TEACHER_SCORES)

        # Compute target blended policy π_new for each state (no grad)
        with torch.no_grad():
            logits_self = rl_model(states_tensor)           # (N, 4)
            pi_self = F.softmax(logits_self, dim=-1)        # (N, 4)

            # Σ_i w_i π_teacher_i(s)
            mix_teacher = torch.zeros_like(pi_self)
            for w, teacher in zip(teacher_weights, teacher_models):
                logits_t = teacher(states_tensor)           # (N, 4)
                pi_t = F.softmax(logits_t, dim=-1)          # (N, 4)
                mix_teacher += w * pi_t

            pi_target = (1.0 - BETA) * pi_self + BETA * mix_teacher
            pi_target = pi_target / pi_target.sum(dim=-1, keepdim=True)

        # Distill blended policy into rl_model
        rl_model.train()
        logits_out = rl_model(states_tensor)                # (N, 4)
        log_probs = F.log_softmax(logits_out, dim=-1)       # (N, 4)
        loss = -(pi_target * log_probs).sum(dim=-1).mean()

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        rl_model.eval()

        print(f"[PHASE 3] Social update done. Loss = {loss.item():.4f}")

        # Auto-save updated RL model so learning persists across runs
        torch.save(rl_model.state_dict(), RL_WEIGHTS_PATH)
        print(f"[PHASE 3] Saved updated RL weights to {RL_WEIGHTS_PATH}")

    # Clear buffer for next game
    GAME_STATES.clear()

    return "ok"


if __name__ == "__main__":
    # battlesnake play -W 11 -H 11 --name PineSnake --url http://localhost:8000 -g solo --browser
    app.run(host="0.0.0.0", port=8000, debug=False)
