from sklearn.linear_model import LinearRegression


x_train = [[1], [2], [3], [4], [5]]
y_train = [2, 4, 6, 8, 10]

# 创建线性回归模型
model = LinearRegression()      

# 训练模型
model.fit(x_train, y_train)

x_test = [[6], [7], [8]]

# 使用模型进行预测
predictions = model.predict(x_test)
print(predictions)