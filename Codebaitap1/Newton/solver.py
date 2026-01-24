import numpy as np
import config as config
from rastrigin_func import gradient_vector, value, hessian

def run_newton(start_point):
    current_x = np.array(start_point, dtype=float)
    
    epsilon = config.E
    max_iter = config.MAX_ITER
    
    history = []
    history.append(value(current_x))
    step_count = 0
    
    for i in range(max_iter):
        grad = gradient_vector(current_x)
        grad_norm = np.linalg.norm(grad)
        
        if grad_norm < epsilon:
            break
            
        H = hessian(current_x)
        
        try:
            step = np.linalg.solve(H, grad) #giải hệ phương trình H * step = grad, nó có nghĩa là step = H^-1 * grad
        except np.linalg.LinAlgError:
            step = 0.01 * grad #nếu H không khả nghịch (định thức = 0) thì dùng bước nhỏ theo hướng gradient
            
        current_x = current_x - step #cập nhật vị trí
        
        step_count += 1
        history.append(value(current_x))

    return current_x, value(current_x), step_count, history