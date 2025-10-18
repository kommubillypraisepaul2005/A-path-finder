import heapq
import matplotlib.pyplot as plt

# ----------------------------------------------------
# Step 1: Define the Grid Environment
# ----------------------------------------------------
class Grid:
    def __init__(self, width, height, start, goal, obstacles):
        self.width = width
        self.height = height
        self.start = start
        self.goal = goal
        self.obstacles = obstacles
        # Create a list of all possible nodes for score initialization later
        self.all_nodes = [(x, y) for x in range(width) for y in range(height)]
     
    def is_valid(self, node):
        x, y = node
        # Check if the node is within bounds and not an obstacle
        return 0 <= x < self.width and 0 <= y < self.height and node not in self.obstacles
     
    def get_neighbors(self, node):
        x, y = node
        # Define 4-directional movement
        neighbors = [(x+1, y), (x-1, y), (x, y+1), (x, y-1)]
        # Filter out neighbors that are not valid
        valid_neighbors = [neighbor for neighbor in neighbors if self.is_valid(neighbor)]
        return valid_neighbors

# ----------------------------------------------------
# Step 2: Implement the A* Search Algorithm
# ----------------------------------------------------
class AStar:
    def __init__(self, grid):
        self.grid = grid
        self.start = grid.start
        self.goal = grid.goal
         
    def manhattan_distance(self, node1, node2):
        # Heuristic function: Manhattan distance
        return abs(node1[0] - node2[0]) + abs(node1[1] - node2[1])
     
    def reconstruct_path(self, came_from, current):
        # Work backwards from the goal to build the path
        path = []
        while current in came_from:
            path.append(current)
            current = came_from[current]
        path.append(self.start) # Add the start node
        path.reverse() # Reverse to get path from start to goal
        return path
     
    def find_path(self):
        # The set of nodes to be evaluated, starting with the start node
        open_set = []
        heapq.heappush(open_set, (0, self.start))
        
        # A map to reconstruct the path
        came_from = {}
        
        # g_score is the cost from start to the current node
        g_score = {node: float('inf') for node in self.grid.all_nodes}
        g_score[self.start] = 0
        
        # f_score is g_score + heuristic (estimated cost to goal)
        f_score = {node: float('inf') for node in self.grid.all_nodes}
        f_score[self.start] = self.manhattan_distance(self.start, self.goal)
         
        while open_set:
            # Get the node in open_set with the lowest f_score
            current_f, current = heapq.heappop(open_set)
             
            if current == self.goal:
                # Goal reached! Reconstruct and return the path.
                return self.reconstruct_path(came_from, current)
             
            for neighbor in self.grid.get_neighbors(current):
                # tentative_g is the distance from start to neighbor through current
                tentative_g = g_score[current] + 1 # Cost of each move is 1
                
                if tentative_g < g_score[neighbor]:
                    # This path to neighbor is better than any previous one. Record it!
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g
                    f_score[neighbor] = tentative_g + self.manhattan_distance(neighbor, self.goal)
                    if neighbor not in [item[1] for item in open_set]:
                        heapq.heappush(open_set, (f_score[neighbor], neighbor))
         
        return None  # No path found if open_set is empty

# ----------------------------------------------------
# Step 3: Visualize the Pathfinding
# ----------------------------------------------------
def visualize_path(grid, path):
    fig, ax = plt.subplots(figsize=(8, 8))
    
    # Draw grid lines
    ax.set_xticks([i for i in range(grid.width + 1)], minor=True)
    ax.set_yticks([i for i in range(grid.height + 1)], minor=True)
    ax.grid(which='minor', color='black', linestyle='-', linewidth=0.5)

    # Draw obstacles
    for obstacle in grid.obstacles:
        ax.add_patch(plt.Rectangle(obstacle, 1, 1, facecolor='gray'))
        
    # Draw path if found
    if path:
        path_x = [node[0] + 0.5 for node in path]
        path_y = [node[1] + 0.5 for node in path]
        ax.plot(path_x, path_y, marker='o', color='gold', markersize=8, linestyle='-')
    
    # Draw start and goal nodes
    ax.add_patch(plt.Rectangle(grid.start, 1, 1, facecolor='blue'))
    ax.add_patch(plt.Rectangle(grid.goal, 1, 1, facecolor='red'))
    
    plt.xlim(0, grid.width)
    plt.ylim(0, grid.height)
    plt.gca().invert_yaxis() # Puts (0,0) in the top-left corner
    ax.set_aspect('equal', adjustable='box')
    plt.title('A* Pathfinding')
    plt.show()

# ----------------------------------------------------
# Step 4: Run the Application
# ----------------------------------------------------
if __name__ == "__main__":
    # Define the grid parameters
    start = (1, 1)
    goal = (8, 8)
    obstacles = [(3, 3), (3, 4), (4, 4), (5, 4), (5, 5), (5, 6), (7, 7), (7, 6)]
    
    # Create grid and A* instances
    grid = Grid(10, 10, start, goal, obstacles)
    astar = AStar(grid)
    
    # Find the path
    path = astar.find_path()
    
    if path:
        print("Path found:", path)
    else:
        print("No path found.")
        
    # Visualize the result
    visualize_path(grid, path)