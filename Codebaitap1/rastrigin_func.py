import numpy as np
import sympy as sp

def khoi_tao_cong_thuc():
    x = sp.symbols('x')
    cong_thuc_thanh_phan = x**2 - 10 * sp.cos(2 * sp.pi * x)
    cong_thuc_dao_ham = sp.diff(cong_thuc_thanh_phan, x)
    cong_thuc_dao_ham_bac_2 = sp.diff(cong_thuc_dao_ham, x)
    ham_tinh_gia_tri_thanh_phan = sp.lambdify(x, cong_thuc_thanh_phan, 'numpy')
    ham_tinh_dao_ham_thanh_phan = sp.lambdify(x, cong_thuc_dao_ham, 'numpy')
    ham_tinh_dao_ham_bac_2 = sp.lambdify(x, cong_thuc_dao_ham_bac_2, 'numpy')

    return ham_tinh_gia_tri_thanh_phan, ham_tinh_dao_ham_thanh_phan, ham_tinh_dao_ham_bac_2

tinh_thanh_phan_f, tinh_thanh_phan_grad, tinh_thanh_phan_grad_bac_2 = khoi_tao_cong_thuc()

def value(vector_x):
    vector_x = np.array(vector_x)
    cac_gia_tri = tinh_thanh_phan_f(vector_x)
    return 30 + np.sum(cac_gia_tri)

def gradient_vector(vector_x):
    vector_x = np.array(vector_x)
    return tinh_thanh_phan_grad(vector_x)

def hessian(vector_x):
    vector_x = np.array(vector_x)
    bac_2 = tinh_thanh_phan_grad_bac_2(vector_x)
    hessian = np.diag(bac_2)
    return hessian