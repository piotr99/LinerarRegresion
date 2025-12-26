import numpy as np

# Dane
X = np.array([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], dtype=np.float32).reshape(-1, 1)
y = np.array([2.1, 3.9, 6.2, 8.1, 10.2, 11.8, 13.9, 16.2, 18.1, 20.1], dtype=np.float32).reshape(-1, 1)
n = len(X)

start_lr = 0.01

for i in range(1):
    current_lr = start_lr + (i * 0.001) # Testujemy co 0.005
    
    w, b = 0.0, 0.0 
    
    for _ in range(100):
        y_pred = w * X + b
        dw = (2/n) * np.sum(X * (y_pred - y))
        db = (2/n) * np.sum(y_pred - y)
        w -= current_lr * dw
        b -= current_lr * db
    quick_loss = np.mean((w * X + b - y)**2)

    # Dalsza nauka (do 1001 epok łącznie)
    # try:
    #     for _ in range(990):
    #         y_pred = w * X + b
    #         dw = (2/n) * np.sum(X * (y_pred - y))
    #         db = (2/n) * np.sum(y_pred - y)
    #         w -= current_lr * dw
    #         b -= current_lr * db
    #     long_loss = np.mean((w * X + b - y)**2)
    # except:
    #     long_loss = 0

    #print(f"LR: {current_lr:.3f} | Błąd (11 epok): {quick_loss:.4f} | Błąd (1001 epok): {long_loss:.4f}")
    print(f"LR: {current_lr:.3f} | Błądepok: {quick_loss:.4f}")


nowe_punkty_x = np.array([11, 12, 13, 15, 12453, 34895], dtype=np.float32)

przewidywane_y = w * nowe_punkty_x + b

for i in range(len(nowe_punkty_x)):
    print(f"Dla mieszkania o {nowe_punkty_x[i]}m2 -> Przewidywana cena to: {przewidywane_y[i]:.2f} tyś zł")

nowe_punkty_y = np.array([21, 23, 25, 29, 24659.14, 69097.92], dtype=np.float32)
przewidywane_x = (nowe_punkty_y-b)/w
for i in range(len(nowe_punkty_y)):
    print(f"X: {nowe_punkty_y[i]} -> Przewidywany Y: {przewidywane_x[i]:.2f}")
