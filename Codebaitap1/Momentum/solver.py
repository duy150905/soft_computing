import numpy as np
import config as config
from rastrigin_func import gradient_vector, value

def run_momentum(start_point):
    current_x = np.array(start_point, dtype=float)
    v = np.zeros_like(current_x) #vận tốc khởi tạo ban đầu là 0
    
    alpha = config.a
    epsilon = config.E
    max_iter = config.MAX_ITER
    beta = config.B
    
    history = []
    history.append(value(current_x)) #lịch sử để vẽ
    step_count = 0 #đếm số bước
    
    for i in range(max_iter):
        grad = gradient_vector(current_x)
        grad_norm = np.linalg.norm(grad)
        
        if grad_norm < epsilon:
            break
            
        v = beta * v + (1 - beta) * grad #cập nhật vận tốc
        current_x = current_x - alpha * v #cập nhật vị trí
        
        step_count += 1
        history.append(value(current_x))

    final_val = value(current_x)
    return current_x, final_val, step_count, history