import numpy as np
import config as config
from rastrigin_func import gradient_vector, value

def run_adagrad(start_point):
    current_x = np.array(start_point, dtype=float)
    
    G = np.zeros_like(current_x) #ma trận tích lũy của các gradient bình phương(khởi tạo ban đầu là 0)
    
    alpha = config.a
    epsilon = config.E
    max_iter = config.MAX_ITER
    
    thamsonho = 1e-8 #là mẫu số trong công thức để tránh chia cho 0
    
    history = []
    history.append(value(current_x)) #lịch sử để vẽ
    step_count = 0 #đếm số bước
    
    for i in range(max_iter):
        grad = gradient_vector(current_x)
        grad_norm = np.linalg.norm(grad)
        
        if grad_norm < epsilon:
            break
            
        G += grad**2 #cập nhật G mới bằng +=
        
        alpha_t = alpha / (np.sqrt(G) + thamsonho)
        current_x = current_x - alpha_t * grad
        
        step_count += 1
        history.append(value(current_x))

    final_val = value(current_x)
    return current_x, final_val, step_count, history