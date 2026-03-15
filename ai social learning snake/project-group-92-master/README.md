The following is for COMP3106 final project

Contributors:
- Laura Jin (101187377)
- Vi
- Ming

NOTE: YOU WILL FIRST NEED TO INSTALL THE BATTLESNAKE CLI FOUND HERE: [Link](https://github.com/BattlesnakeOfficial/rules/tree/main/cli)

DIRECTORIES:
- data - CSV file data for each snake. 
    This would usually include at least 50 CSV files per snake,
    but we included just three for space reasons
- phase_data - Where the cloned policy and refined policy go to 
    These are used in phases 2 and 3. We included our final
    cloned policies and refined policies in this folder
- Phase1 - Code for Phase 1
- Phase2 - Code for Phase 2
- Phase3 - Code for Phase3
- snakes 
    Each folder contains a "teacher" snake we found on GitHub
    Due to multiple limitations (outdated API, old Python version, outdated libraries, etc.), we were only able to gather a limited about
    "BattleSnakeTwo" is the snake that works the best, so we use it as our teacher
    See disclaimer at the bottom
- teacher_rollouts - Contains the .npy file made from the CSV files
- util - Extra utility files used

TO JUST RUN SNAKES IN PHASE2 AND PHASE3:
- Navigate to Phase2 directory, and run "python server.py"
- Run the following command:
battlesnake play -W 11 -H 11 --name PineSnake --url http://localhost:8080 -g solo --browser

- To run Phase 3, navigate to the Phase3 directory, and run "python server.py"
- Run the following command:
battlesnake play -W 11 -H 11 --name PineSnake --url http://localhost:8000 -g solo --browser

TO RUN ENTIRE PROCESS (NOTE THAT transitions.npy, and anything in phase_data WILL BE OVERWRITTEN):
- run 'pip3 install -r requirements.txt'
- For each snake in the "snakes" folder, navigate to their folders run the following in SEPARATE terminals:
    - BattleJake: python battlejake.py
    - BattleSnakeTwo: python main.py
    - Pampos: python pampos.py

- In main.py, fill in BATTLEJAKE_PORT, BATTLESNAKETWO_PORT, and PAMPOS_PORT
with their respective ports shown in the terminal
- Run main.py (python main.py)
- Navigate to the Phase1 directory, and run Work.py (python Work.py)
- Follow the above steps to run phases 2 and 3

DISCLAIMER - REGARDING THE SNAKES FOUND ON GITHUB
- All of them were tweaked in some way to get them working with the current API
  We did not spend much time tryign to fix them after that.
- The three snakes were the best ones we could find that didn't take as much
  time to fix