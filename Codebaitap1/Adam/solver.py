import numpy as np
import config as config
from rastrigin_func import gradient_vector, value

def run_adam(start_point):
    current_x = np.array(start_point, dtype=float)
    
    m = np.zeros_like(current_x) # vận tốc momentum
    v = np.zeros_like(current_x) # Trung bình trượt mã của hàm gradient bình phương
    
    alpha = config.a
    epsilon = config.E
    max_iter = config.MAX_ITER
    beta = config.B
    
    p = 0.999 
    
    eps_stable = 1e-8
    
    history = [value(current_x)]
    step_count = 0
    
    for i in range(max_iter):
        t = i + 1 # Bước thời gian thực tế
        grad = gradient_vector(current_x)
        
        if np.linalg.norm(grad) < epsilon:
            break
            
        m = beta * m + (1 - beta) * grad #cập nhật vận tốc
        
        v = p * v + (1 - p) * (grad ** 2) #cập nhật trung bình trượt mã của hàm gradient bình phương
        
        m_hat = m / (1 - beta ** t) #hiệu chỉnh sai lệch cho vận tốc
        v_hat = v / (1 - p ** t) #hiệu chỉnh sai lệch cho trung bình trượt mã của hàm gradient bình phương
        
        current_x = current_x - alpha * m_hat / (np.sqrt(v_hat) + eps_stable) #cập nhật vị trí
        
        step_count += 1
        history.append(value(current_x))

    return current_x, value(current_x), step_count, history