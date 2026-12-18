from sklearn.preprocessing import MinMaxScaler

X_train = [[-1, 2], [-0.5, 6], [0, 10], [1, 18]]

transformer = MinMaxScaler(feature_range=(0, 1))

x_train_new=transformer.fit_transform(X_train)

print(f'归一化后的数据为: \n{x_train_new}')
