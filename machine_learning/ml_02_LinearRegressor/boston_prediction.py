import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.metrics import mean_squared_error

np.random.seed(42)

# 真实关系: y = 50 + 10*x1 + 8*x2 - 5*x3 + noise
n_train, n_test = 30, 100
n_noise = 22  # 22 个噪声特征

def generate_data(n):
    X_real = np.random.uniform(0, 10, (n, 3))
    y = 50 + 10*X_real[:, 0] + 8*X_real[:, 1] - 5*X_real[:, 2]
    y += np.random.normal(0, 5, n)
    X_noise = np.random.normal(0, 1, (n, n_noise))
    X = np.hstack([X_real, X_noise])
    return X, y

X_train, y_train = generate_data(n_train)
X_test, y_test = generate_data(n_test)

models = {
    'OLS (无正则)': LinearRegression(),
    'Ridge (alpha=20)': Ridge(alpha=20),
    'Lasso (alpha=2)': Lasso(alpha=2, max_iter=10000)
}

print(f"{'模型':<20}{'训练RMSE':<12}{'测试RMSE':<12}")
print("-" * 44)

coefs = {}
for name, model in models.items():
    model.fit(X_train, y_train)
    train_rmse = np.sqrt(mean_squared_error(y_train, model.predict(X_train)))
    test_rmse = np.sqrt(mean_squared_error(y_test, model.predict(X_test)))
    coefs[name] = model.coef_
    print(f"{name:<20}{train_rmse:<12.3f}{test_rmse:<12.3f}")

# 打印前 3 个真实特征和部分噪声特征的系数
print("\n系数对比 (前3个真实特征 + 前5个噪声特征):")
print(f"{'特征':<10}{'OLS':<12}{'Ridge':<12}{'Lasso':<12}")
print("-" * 46)
feature_names = ['x1(真实)', 'x2(真实)', 'x3(真实)'] + [f'噪声{i+1}' for i in range(5)]
for i, fname in enumerate(feature_names):
    print(f"{fname:<10}{coefs['OLS (无正则)'][i]:<12.3f}"
          f"{coefs['Ridge (alpha=20)'][i]:<12.3f}"
          f"{coefs['Lasso (alpha=2)'][i]:<12.3f}")

# 可选：画系数柱状图
import matplotlib.pyplot as plt
plt.rcParams['font.sans-serif'] = ['SimHei', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

fig, ax = plt.subplots(figsize=(12, 5))
x_pos = np.arange(len(feature_names))
width = 0.25
ax.bar(x_pos - width, coefs['OLS (无正则)'][:8], width, label='OLS')
ax.bar(x_pos, coefs['Ridge (alpha=20)'][:8], width, label='Ridge')
ax.bar(x_pos + width, coefs['Lasso (alpha=2)'][:8], width, label='Lasso')
ax.set_xticks(x_pos)
ax.set_xticklabels(feature_names, rotation=30)
ax.axhline(0, color='black', linewidth=0.8)
ax.set_ylabel('系数值')
ax.set_title('OLS vs Ridge vs Lasso 系数对比')
ax.legend()
ax.grid(alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('coef_comparison.png', dpi=150)
plt.show()