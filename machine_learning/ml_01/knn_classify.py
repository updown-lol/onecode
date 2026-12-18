"""
KNN--分类
"""
from sklearn.neighbors import KNeighborsClassifier

x_train = [[0], [1], [2], [3]]
y_train = [0, 0, 1, 1]
x_test = [[5]]
estiamor = KNeighborsClassifier(n_neighbors=2)
estiamor.fit(x_train, y_train)
y_predict = estiamor.predict(x_test)
print(f'预测值为: {y_predict}')