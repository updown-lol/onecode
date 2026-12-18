from sklearn.preprocessing import StandardScaler

X_train = [[-1, 2], [-0.5, 6], [0, 10], [1, 18]]

transformer = StandardScaler()

x_train_new=transformer.fit_transform(X_train)

print(f'标准化后的数据为: \n{x_train_new}')
print(f'均值为: {transformer.mean_}')
print(f'方差为:{transformer.var_}')
