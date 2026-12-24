from flight_environment import FlightEnvironment
from path_planner import plan_path
from trajectory_generator import plan_trajectory, plot_trajectory

start = (1,2,0)
goal = (18,18,3)

# --------------------------------------------------------------------------------------------------- #
# Call your path planning algorithm here. 
# The planner should return a collision-free path and store it in the variable `path`. 
# `path` must be an N×3 numpy array, where:
#   - column 1 contains the x-coordinates of all path points
#   - column 2 contains the y-coordinates of all path points
#   - column 3 contains the z-coordinates of all path points
# This `path` array will be provided to the `env` object for visualization.

# Random obstacles can cover a fixed endpoint. Retry with a new map if needed.
for _ in range(20):
    env = FlightEnvironment(50)
    if not env.is_collide(start) and not env.is_collide(goal):
        break
else:
    raise RuntimeError("Could not generate a map with free start and goal points.")

path = plan_path(env, start, goal)

# --------------------------------------------------------------------------------------------------- #


times, trajectory, method = plan_trajectory(env, path)
plot_trajectory(times, trajectory, path, method, env)
env.plot_cylinders(path)

# You must manage this entire project using Git. 
# When submitting your assignment, upload the project to a code-hosting platform 
# such as GitHub or GitLab. The repository must be accessible and directly cloneable. 
#
# After cloning, running `python3 main.py` in the project root directory 
# should successfully execute your program and display:
#   1) the 3D path visualization, and
#   2) the trajectory plot.
#
# You must also include the link to your GitHub/GitLab repository in your written report.
