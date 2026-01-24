import matplotlib.pyplot as plt

def ve_do_thi(data_20_lan):
    plt.figure(figsize=(10, 6))
    
    print("Đang vẽ đồ thị...")
    for i, lich_su_mot_lan in enumerate(data_20_lan):
        plt.plot(lich_su_mot_lan, alpha=0.6, linewidth=1.5, label=f'Run {i+1}')
        break

    plt.title('Đồ thị hội tụ sau 20 lần chạy (Gradient Descent)', fontsize=14)
    plt.xlabel('Số vòng lặp (t)', fontsize=12)
    plt.ylabel('Giá trị hàm f(x)', fontsize=12)
    plt.grid(True, linestyle='--', alpha=0.5)
    
    plt.ylim(0, 100) 
    
    plt.show()