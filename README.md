# Soft Computing - Rastrigin Optimization

This project demonstrates the implementation and comparison of various **Optimization Algorithms** used to find the global minimum of the **Rastrigin Function**—a non-convex function often used as a performance test problem for optimization algorithms.

## 📋 Implemented Algorithms
The repository includes Python implementations of the following algorithms:

1.  **Gradient Descent** (Standard)
2.  **Momentum** (Gradient Descent with Momentum)
3.  **Adagrad** (Adaptive Gradient Algorithm)
4.  **Adam** (Adaptive Moment Estimation)
5.  **Newton's Method** (Second-order optimization using the Hessian Matrix)

## 🛠 Prerequisites
To run this project, you need **Python 3.x** and the following libraries:

**```
bash
pip install numpy matplotlib sympy
```**
```**
# 📂 Project Structure
**```
Soft_Computing/
├──CodeBaiTap
│   ├── config.py           # Configuration (Learning rate, Max iter, etc.)
|   ├── rastrigin_func.py   # Rastrigin function, Gradient logic
|   ├── vedpthi.py          # Drawing graph
|   ├── solver.py           # Gradient Descen Logic
|   └── main.py
├── Codebaitap1/
│   ├── config.py           # Configuration (Learning rate, Max iter, etc.)
│   ├── rastrigin_func.py   # Rastrigin function, Gradient, and Hessian logic
│   ├── vedothi.py          # Drawing graph
│   ├── Adagrad/
│   │   ├── main.py
│   │   └── solver.py       # Adagrad algorithm logic
│   ├── Adam/
│   │   ├── main.py         
│   │   └── solver.py       # Adam algorithm logic
│   ├── Newton/
│   │   ├── main.py
│   │   └── solver.py       # Newton algorithm logic
│   └── Momentum/
│       ├── main.py
│       └── solver.py       # Momentum algorithm logic
```**
