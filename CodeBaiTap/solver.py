import numpy as np
import config
from rastrigin_func import gradient_vector, value

def run_gradient_descent(start_point):
    current_x = np.array(start_point, dtype=float)
    #current = present 
    alpha = config.a
    epsilon = config.E
    max_iter = config.MAX_ITER
    history = []
    history.append(value(current_x))
    #3 cái ở trên để đỡ ghi config.... cho đỡ rối
    step_count = 0
    
    for i in range(max_iter):
        grad = gradient_vector(current_x)
        grad_norm = np.linalg.norm(grad)
        if grad_norm < epsilon:
            break
        current_x = current_x - alpha * grad
        step_count += 1
        history.append(value(current_x))

    final_val = value(current_x)
    return current_x, final_val, step_count, history