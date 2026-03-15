import os
import random
from pathfinding.finder.a_star import AStarFinder
from pathfinding.core.heuristic import manhattan, octile
from pathfinding.core.grid import Grid
import typing
import numpy as np
import copy

import sys
sys.path.insert(0, "../../util")
import extract_data

"""
This is a simple Battlesnake server written in Python.
For instructions see https://github.com/BattlesnakeOfficial/starter-snake-python/README.md
"""

def random_point(x,y):
  x = random.randint(0,x-1)
  y = random.randint(0,y-1)
  return (x,y)

# given current position and next, find which move will lead us there
def choose_move(curr, next):
  if next[0] != curr[0]:
    x_diff = next[0] - curr[0]
    if x_diff > 0:
      return "right"
    else:
      return "left" 

  if next[1] != curr[1]:
    y_diff = next[1] - curr[1]
    if y_diff > 0:
      return "up"
    else:
      return "down"
  


def dict_to_list(dict):
      # example: dict = {'x' : 3, 'y' : 5}
      return (dict['x'], dict['y'])

def info() -> typing.Dict:
    # This function is called when you register your Battlesnake on play.battlesnake.com
    # It controls your Battlesnake appearance and author permissions.
    # TIP: If you open your Battlesnake URL in browser you should see this data
    return {
        "apiversion": "1",
        "author": "alexangeli",  # TODO: Your Battlesnake Username
        "color": "#ff3399",  # TODO: Personalize
        "head": "earmuffs",  # TODO: Personalize
        "tail": "mouse",  # TODO: Personalize
    }

def start(game_state: typing.Dict):

    global file_path
    data_path = "../../data/Pampos"
    file_name = "data"

    count = len(os.listdir(data_path))
    file_name = file_name + str(count) + ".csv"
    file_path = data_path + "/" + file_name
    # This function is called everytime your snake is entered into a game.
    # cherrypy.request.json contains information about the game that's about to be played.
    print("START")
    return "ok"

def get_closest_food(data):
#begin changes
  d=[]
  for food in data["board"]["food"]:
    youX = data["you"]["head"]["x"]
    foodX = food['x']
    youY = data["you"]["head"]["y"]
    foodY = food['y']

    curD = ( ( ( ( foodX - youX)**2 ) + ( (foodY - youY)**2) ) ** (1/2) ) # 0.5 ????
    d.append((int(curD)))

  minIndex = d.index(min(d))
  
  return data["board"]["food"][minIndex]

def find_obstacles(data):
  height = data['board']['height']
  width = data['board']['width']

  obstacles = list()

  snakes = data["board"]["snakes"]

  for snake in snakes:
    for part in snake['body']:
      if dict_to_list(part) not in obstacles:
        obstacles.append(dict_to_list(part))
    if not (snake["id"]==data["you"]["id"]):
      head = dict_to_list(snake['head'])

      if head[0] + 1 < width:
        obstacles.append((head[0]+1, head[1]))

      if head[0] - 1 >= 0:
        obstacles.append((head[0]-1, head[1]))

      if head[1] + 1 < height:
        obstacles.append((head[0], head[1]+1))

      if head[1] - 1 >= 0:
        obstacles.append((head[0], head[1]-1))

  obstacles = set(obstacles) # remove duplicates

  return obstacles

def move(data: typing.Dict) -> typing.Dict:
    global path
    game_data = copy.deepcopy(data)
    # This function is called on every turn of a game. It's how your snake decides where to move.
    # Valid moves are "up", "down", "left", or "right".
    # TODO: Use the information in cherrypy.request.json to decide your next move.
    width = data['board']['width']
    height = data['board']['height']
    all_food = [dict_to_list(elt) for elt in data['board']['food']]
    health = data['you']['health']

    grid = np.ones((height,width), dtype=np.int8)

    obstacles = find_obstacles(data)
    
    head_x = data['you']['head']['x']
    head_y = data['you']['head']['y']
    head = (head_x, head_y)
    
    for elt in obstacles:
      # mark where are the obstacles
      if list(elt) != list(head):
        grid[elt[1], elt[0]] = 0
    finder = AStarFinder(heuristic=manhattan)
    grid = Grid(matrix = grid)
    start = grid.node(head[0], head[1])

    food = get_closest_food(data)
    food = dict_to_list(food)

    while True:
      # while True:
        #execute until we return
      end = grid.node(food[0], food[1])
      path, runs = finder.find_path(start, end, grid)
      try:
        next_coordinate = path[1]
        x = next_coordinate.x
        y = next_coordinate.y
        # x, y = next_coordinate.position
        move = choose_move(head, [x, y])
        extract_data.extract_data(game_data, file_path, move)
        return {"move": move}
        # if there's no path to the closest one
        # redirect to a random food with a path  
      except:
        food = random.choice(all_food)
        continue


    # if health < 85:
    #   food = self.get_closest_food(data)
    #   food = dict_to_list(food)
    # else:
    #   while 1:
    #     food = random_point(width,height)
    #     if food not in obstacles and food not in all_food:
    #       #good to go
    #       end = grid.node(food[0], food[1])
    #       path, runs = finder.find_path(start, end, grid)
    #       if path:
    #         next_coordinate = path[1]
    #         move = choose_move(head, next_coordinate)
    #         print(f"MOVE: {move}")
    #         return {"move": move}
    #       else:
    #         continue

    # while 1:
    #   end = grid.node(food[0], food[1])
    #   path, runs = finder.find_path(start, end, grid)
    #   if not path:
    #     food = random_point(width,height)
    #     continue
    #   else:
    #     break

    # next_coordinate = path[1]
    # move = choose_move(head, next_coordinate)
    # print(f"MOVE: {move}")
    # return {"move": move}

    

    #lets choose a move
    

    #now we need to decide what move will take the snake to the next coordinate
    # move = choose_move(head, [x, y])

    # print("Test")
    # print(f"MOVE: {move}")
    extract_data.extract_data(data, path, 'up')
    return {"move": 'up'}

def end(game_state: typing.Dict):
    # This function is called when a game your snake was in ends.
    # It's purely for informational purposes, you don't have to make any decisions here.

    print("END")
    return "ok"

file_name = "data"
file_path = ""
if __name__ == "__main__":
    from server import run_server

    run_server({"info": info, "start": start, "move": move, "end": end})
