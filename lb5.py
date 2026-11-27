import numpy as np

cultures = ["Жито (x1)", "Овес (x2)", "Пшениця (x3)", "Гречка (x4)"]
F = np.array([
    [15, 10,  9, 7],
    [19, 13,  8, 6],
    [20, 12, 12, 4],
    [21, 15, 10, 4]
], dtype=float)

def bayes_criterion(matrix, probs):
    """Критерій Байєса для F+ (максимізація сподіваного прибутку)"""
    scores = matrix @ probs
    best_idx = np.argmax(scores)
    return scores, best_idx

P_a = np.array([0.2, 0.2, 0.3, 0.3])
scores_a, best_a = bayes_criterion(F, P_a)

print("=== а) Критерій Байєса (відомі ймовірності) ===")
for name, val in zip(cultures, scores_a):
    print(f"  {name}: {val:.2f} млн грн")
print(f"Оптимальне рішення: {cultures[best_a]}\n")


n = F.shape[1]
ranks = [3, 2, 1, 4]
P_b = np.array([2 * (n - j + 1) / (n * (n + 1)) for j in ranks])
scores_b, best_b = bayes_criterion(F, P_b)

print("=== б) Перша формула Фішберна + Байєс ===")
print(f"Оцінки ймовірностей (theta_1..4): {P_b}")
for name, val in zip(cultures, scores_b):
    print(f"  {name}: {val:.2f} млн грн")
print(f"Оптимальне рішення: {cultures[best_b]}\n")


P_c = np.full(n, 1.0 / n)
scores_c, best_c = bayes_criterion(F, P_c)

print("=== в) Принцип Бернуллі-Лапласа + Байєс ===")
for name, val in zip(cultures, scores_c):
    print(f"  {name}: {val:.2f} млн грн")
print(f"Оптимальне рішення: {cultures[best_c]}\n")


print("=== г) Критерії Вальда та Севіджа ===")

row_mins = np.min(F, axis=1)
best_wald = np.argmax(row_mins)
print("1) Критерій Вальда (мінімальні прибутки):")
for name, val in zip(cultures, row_mins):
    print(f"  {name}: {val:.2f} млн грн")
print(f"Оптимальне рішення за Вальдом: {cultures[best_wald]}\n")

col_maxs = np.max(F, axis=0)
R = col_maxs - F  
row_max_risks = np.max(R, axis=1)
min_risk = np.min(row_max_risks)
best_savage_indices = np.where(row_max_risks == min_risk)[0]

print("2) Матриця ризиків R-:")
print(R)
print("Максимальні ризики по стратегіях:")
for name, val in zip(cultures, row_max_risks):
    print(f"  {name}: {val:.2f} млн грн")
best_savage_names = ", ".join(cultures[i] for i in best_savage_indices)
print(f"Оптимальне рішення за Севіджем: {best_savage_names}")