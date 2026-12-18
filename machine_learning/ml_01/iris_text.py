import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.neighbors import KNeighborsClassifier  # 1. 导入 KNN
from sklearn.metrics import classification_report, accuracy_score

# 加载并划分数据
iris = load_iris()
X, y = iris.data, iris.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# 2. 定义 KNN 模型
knn = KNeighborsClassifier()

# 3. 定义 KNN 的参数网格
# n_neighbors: K值（找最近的几个邻居）
# weights: 权重机制（uniform: 等权；distance: 距离越近权重越大）
# p: 距离度量（1: 曼哈顿距离；2: 欧氏距离）
param_grid_knn = {
    'n_neighbors': [3, 5, 7, 9, 11],
    'weights': ['uniform', 'distance'],
    'p': [1, 2]
}

# 4. 配置 GridSearchCV
grid_search_knn = GridSearchCV(estimator=knn, 
                               param_grid=param_grid_knn, 
                               cv=5, 
                               scoring='accuracy',
                               n_jobs=-1,
                               verbose=1)

# 5. 开始训练
print("开始 KNN 网格搜索...")
grid_search_knn.fit(X_train, y_train)

# 6. 输出结果
print("\n--- KNN 搜索结果 ---")
print(f"最佳参数组合: {grid_search_knn.best_params_}")
print(f"最佳交叉验证平均得分: {grid_search_knn.best_score_:.4f}")

# 7. 最终测试集评估
best_knn = grid_search_knn.best_estimator_
y_pred_knn = best_knn.predict(X_test)

print("\n--- 最终测试集评估 ---")
print(f"测试集准确率: {accuracy_score(y_test, y_pred_knn):.4f}")
print(classification_report(y_test, y_pred_knn))