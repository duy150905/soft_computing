# main.py
import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__)) #xác định đường dẫn hiện tại
parent_dir = os.path.dirname(current_dir) #cắt đi tên file trong đường dẫn để lấy đường dẫn thư mục cha
sys.path.append(parent_dir) #thêm thư mục cha vào sys.path để có thể import module từ thư mục cha
import numpy as np
import config
from solver import run_adagrad
import draw as draw

def main():

    print(f"Số lần chạy: {config.RUN} | Max Iter: {config.MAX_ITER} | Alpha: {config.a} | E: {config.E} | B: {config.B}")
    print("-" * 60)

    results = []
    ve = []

    for i in range(config.RUN):
        random_start = np.random.uniform(config.MIN, config.MAX, config.BIEN) #random 3 điểm khởi tạo
        
        x, val, step, his = run_adagrad(random_start) #gọi hàm giải thuật Adagrad

        results.append(val)
        ve.append(his)
        giatrihisnhonhat= min(his)
        giatrihislonnhat= max(his)
        print(f"Lần {i}: f(x) = {val} | Số bước: {step} | x = {x} | Min history: {giatrihisnhonhat} | Max history: {giatrihislonnhat}")

    print("-" * 60)
    print("=== KẾT QUẢ ===")
    print(f"Min : {np.min(results)}")
    print(f"Max : {np.max(results)}")
    print(f"Mean: {np.mean(results)}")
    print(f"Std : {np.std(results)}")

    draw.ve_do_thi(ve)
if __name__ == "__main__":
    main()