import subprocess
import sys
import os
sys.path.insert(0, "./util")
import parser

# Replace
BATTLEJAKE_PORT = ""
BATTLESNAKETWO_PORT = ""
PAMPOS_PORT = ""

# Can change
NUM_RUNS = 50
DIRECTORY = os.getcwd()
DATA_FOLDER = "data/BattleSnakeTwo"

command = ["battlesnake", "play", "-W", "11", "-H", "11", 
            "--url", f"http://localhost:{BATTLEJAKE_PORT}", 
            "--url", f"http://localhost:{BATTLESNAKETWO_PORT}",
            "--url", f"http://localhost:{PAMPOS_PORT}",
            "-g", "solo"]

# Runs 50 battlesnake games, and then parses the data to be used for each phase
for i in range(0, NUM_RUNS):
    subprocess.run(command)

parser.parse_data(os.path.join(DIRECTORY, DATA_FOLDER))



