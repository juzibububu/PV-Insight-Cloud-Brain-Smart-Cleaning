import math
import heapq

class Node:
    def __init__(self, x, y, cost=0, parent=None):
        self.x = x
        self.y = y
        self.cost = cost
        self.parent = parent
        self.g = 0
        self.h = 0
        self.f = 0
    def __lt__(self, other):
        return self.f < other.f

def heuristic(node, goal, method='euclidean'):
    if method == 'euclidean':
        return math.sqrt((node.x - goal.x)**2 + (node.y - goal.y)**2)
    elif method == 'manhattan':
        return abs(node.x - goal.x) + abs(node.y - goal.y)
    elif method == 'chebyshev':
        return max(abs(node.x - goal.x), abs(node.y - goal.y))
    else:
        return math.sqrt((node.x - goal.x)**2 + (node.y - goal.y)**2)

def is_valid(x, y, grid, grid_size):
    return 0 <= x < grid_size[0] and 0 <= y < grid_size[1] and grid[x][y] == 0

def get_neighbors(node, grid, grid_size, diagonal_movement=False):
    neighbors = []
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1)]
    
    if diagonal_movement:
        directions.extend([(1, 1), (1, -1), (-1, 1), (-1, -1)])
    
    for dx, dy in directions:
        new_x = node.x + dx
        new_y = node.y + dy
        
        if is_valid(new_x, new_y, grid, grid_size):
            cost = 1.414 if (dx != 0 and dy != 0) else 1
            neighbors.append(Node(new_x, new_y, cost))
    
    return neighbors

def astar(grid, start, goal, diagonal_movement=False, heuristic_method='euclidean'):
    grid_size = (len(grid), len(grid[0]))
    
    start_node = Node(start[0], start[1])
    goal_node = Node(goal[0], goal[1])
    
    open_list = []
    closed_set = set()
    
    heapq.heappush(open_list, start_node)
    
    while open_list:
        current_node = heapq.heappop(open_list)
        
        if current_node.x == goal_node.x and current_node.y == goal_node.y:
            path = []
            while current_node:
                path.append((current_node.x, current_node.y))
                current_node = current_node.parent
            return path[::-1]
        
        closed_set.add((current_node.x, current_node.y))
        
        for neighbor in get_neighbors(current_node, grid, grid_size, diagonal_movement):
            if (neighbor.x, neighbor.y) in closed_set:
                continue
            
            tentative_g = current_node.g + neighbor.cost
            
            if tentative_g < neighbor.g or neighbor not in open_list:
                neighbor.g = tentative_g
                neighbor.h = heuristic(neighbor, goal_node, heuristic_method)
                neighbor.f = neighbor.g + neighbor.h
                neighbor.parent = current_node
                
                if neighbor not in open_list:
                    heapq.heappush(open_list, neighbor)
    
    return None

def print_grid(grid, path=None, start=None, goal=None):
    for i in range(len(grid)):
        row = []
        for j in range(len(grid[0])):
            if (i, j) == start:
                row.append('S')
            elif (i, j) == goal:
                row.append('G')
            elif path and (i, j) in path:
                row.append('*')
            elif grid[i][j] == 1:
                row.append('#')
            else:
                row.append('.')
        print(''.join(row))

if __name__ == "__main__":
    grid = [
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 1, 1, 1, 1, 0, 1, 0],
        [0, 0, 0, 0, 1, 0, 1, 0],
        [0, 1, 1, 0, 1, 0, 1, 0],
        [0, 0, 1, 0, 0, 0, 1, 0],
        [0, 1, 1, 0, 1, 1, 1, 0],
        [0, 0, 0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0, 0, 0]
    ]
    
    start = (0, 0)
    goal = (7, 7)
    
    print("Grid:")
    print_grid(grid, start=start, goal=goal)
    print()
    
    path = astar(grid, start, goal, diagonal_movement=True)
    
    if path:
        print(f"Path found! Length: {len(path)}")
        print("Path:")
        print_grid(grid, path, start, goal)
        print("Path coordinates:", path)
    else:
        print("No path found!")
