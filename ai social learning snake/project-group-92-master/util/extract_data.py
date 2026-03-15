import csv
import json
import copy
import os

ACTION_TO_INDEX = {
    "up": 0,
    "down": 1,
    "left": 2,
    "right": 3
}

# Extract data from JSON to put into CSV file
def extract_data(game_state, game_file, action):
    a = ACTION_TO_INDEX[action]
    my_snake = game_state["board"]["snakes"][0]["body"]

    snake_head = (my_snake[0]['x'], my_snake[0]['y'])
    snake_body = []

    for i in range(1, len(my_snake)):
        snake_body.append((my_snake[i]['x'], my_snake[i]['y']))

    food_list = []
    food = game_state["board"]["food"]

    other_snakes = []

    enemy_snake_heads = []
    enemy_snake_bodies = []

    in_danger_zone = 0

    for i in range(1, len(game_state["board"]["snakes"])):
        other_snakes.append(game_state["board"]["snakes"][i]["body"])
    
    for i in other_snakes:
        temp_head = [(i[0]['x'], i[0]['y'])]
        temp_body = []
        
        for j in range(1, len(i)):
            temp_body.append((i[j]['x'], i[j]['y']))
        
        enemy_snake_heads.append((i[0]['x'], i[0]['y']))
        enemy_snake_bodies.append(copy.deepcopy(temp_body))
    
    for i in food:
        food_list.append((i['x'], i['y']))

    if snake_head[0] == 0 or snake_head[1] == 0 or snake_head[0] == 10 or snake_head[1] == 10:
        in_danger_zone = 1
    
    for i in range(0, len(enemy_snake_heads)):
        e_h = enemy_snake_heads[0]

        snake_length = len(snake_body)
        enemy_snake_length = len(enemy_snake_bodies[i])

        head_distance = (abs(e_h[0] - snake_head[0]), abs(e_h[1] - snake_head[1]))

        if head_distance[0] == 1 and head_distance[0] == 0:
            if enemy_snake_length >= snake_length:
                in_danger_zone = 1
        
        elif head_distance[0] == 0 and head_distance[1] == 1:
            if enemy_snake_length >= snake_length:
                in_danger_zone = 1
    
    path = game_file

    file_exists = os.path.isfile(path)

    # state that we weant
    field_names = ["teacher_head", "teacher_body", "enemy_heads", "enemy_bodies", "food", "hazard", "in_danger", "action"]
    
    data_dict = {}

    data_dict["teacher_head"] = json.dumps(snake_head)
    data_dict["teacher_body"] = json.dumps(snake_body)
    data_dict["enemy_heads"] = json.dumps(enemy_snake_heads)
    data_dict["enemy_bodies"] = json.dumps(enemy_snake_bodies)
    data_dict["food"] = json.dumps(food_list)
    data_dict["hazard"] = 0
    data_dict["in_danger"] = in_danger_zone
    data_dict["action"] = a

    with open(path, "a", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=field_names)

        if not file_exists:
            writer.writeheader()
        
        writer.writerow(data_dict)

    