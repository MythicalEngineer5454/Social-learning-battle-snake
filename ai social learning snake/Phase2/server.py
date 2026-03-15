import os
from flask import Flask, request, jsonify

from agents import RLAgent  # your DQN agent that uses BattlesnakeBC inside



# Board size used when constructing the model (must match the game, e.g., 11x11)
BOARD_SIZE = 11

# How often to save checkpoints (in completed games)
SAVE_EVERY_N_GAMES = 50


app = Flask(__name__)

# Single global agent instance for all games
agent = RLAgent(board_size=BOARD_SIZE)

games_played = 0  # count how many games we've finished



@app.get("/")
def index():
    """
    Info endpoint required by Battlesnake. It tells Battlesnake
    about your snake (color, head, tail, etc.).
    """
    return jsonify({
        "apiversion": "1",
        "author": "your-name-or-handle",
        "color": "#00FF00",
        "head": "beluga",
        "tail": "round-bum",
    })


@app.post("/start")
def start():
    """
    Called by Battlesnake at the beginning of each game.
    Use this to reset any per-game state in the agent.
    """
    data = request.get_json()

    game_id = data["game"]["id"]
    board = data["board"]
    you = data["you"]

    print(f"[START] Game {game_id} - board {board['width']}x{board['height']} - you: {you['id']}")

    # Reset agent's per-episode state
    agent.reset_episode()

    # to match the config from GET "/".
    return jsonify({
        "apiversion": "1",
        "author": "your-name-or-handle",
        "color": "#00FF00",
        "head": "beluga",
        "tail": "round-bum",
    })


@app.post("/move")
def move():
    """
    Called on every game turn. We:
      1. Pass the game_state JSON to our RLAgent.
      2. Agent encodes the state, updates from last transition, picks an action.
      3. Return that action as a move string.
    """
    data = request.get_json()
    game_id = data["game"]["id"]
    turn = data["turn"]

    # Ask the agent for a move ("up"/"down"/"left"/"right")
    move_str = agent.get_move(data)

    print(f"[MOVE] Game {game_id} Turn {turn}: {move_str}")

    return jsonify({
        "move": move_str,

    })


@app.post("/end")
def end():
    """
    Called when the game is over. We use this to:
      - Give the final death penalty (-50) to the agent.
      - Optionally save the refined model every N games.
    """
    global games_played

    data = request.get_json()
    game_id = data["game"]["id"]
    you = data["you"]

    # reach /end, we died.
    died = True

    agent.end_game(died=died)
    games_played += 1

    print(f"[END] Game {game_id} finished. Total completed games: {games_played}")

    #save refined model every N games
    if games_played % SAVE_EVERY_N_GAMES == 0:
        agent.save_model()
        print(f"[CHECKPOINT] Saved model after {games_played} games.")

    return "ok"




if __name__ == "__main__":
    # Host 0.0.0.0 so the Battlesnake CLI can hit it
    port = int(os.environ.get("PORT", 8080))
    print(f"Starting Battlesnake server on port {port}...")
    app.run(host="0.0.0.0", port=port)
