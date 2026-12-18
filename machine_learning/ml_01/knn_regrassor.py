from sklearn.neighbors import KNeighborsRegressor
x_train = [[0,0,1], [1,1,0], [0,2,1], [3,3,0],[5,5,6]]
y_train = [0.1, 0.2, 0.3, 0.4,0.5]
x_test = [[5,5,6]]
estiamor = KNeighborsRegressor(n_neighbors=2)   
y_predict = estiamor.fit(x_train, y_train).predict(x_test)

print(f'预测值为: {y_predict}')
