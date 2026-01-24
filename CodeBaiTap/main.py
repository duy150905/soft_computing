# main.py
import numpy as np
import config
from solver import run_gradient_descent
import vedothi

def main():

    print(f"Số lần chạy: {config.RUN} | Max Iter: {config.MAX_ITER} | Alpha: {config.a}")
    print("-" * 60)

    results = []
    ve = []

    for i in range(config.RUN):
        random_start = np.random.uniform(config.MIN, config.MAX, config.BIEN)
        
        x, val, step, his = run_gradient_descent(random_start)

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

    vedothi.ve_do_thi(ve)
if __name__ == "__main__":
    main()