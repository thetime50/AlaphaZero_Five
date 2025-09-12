import tensorflow as tf
import numpy as np

# 检查GPU是否可用
if not tf.config.list_physical_devices('GPU'):
    print("没有可用的GPU")
    exit()

# 创建一个简单的CNN模型用于推理
model = tf.keras.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(28, 28, 1)),
    tf.keras.layers.MaxPooling2D((2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(10, activation='softmax')
])

# 编译模型
model.compile(optimizer='adam',
              loss='sparse_categorical_crossentropy',
              metrics=['accuracy'])

# 创建随机输入数据（模拟MNIST图像）
batch_size = 64
dummy_images = np.random.random((batch_size, 28, 28, 1)).astype(np.float32)
dummy_labels = np.random.randint(0, 10, (batch_size,))

# 进行推理（这会触发cuDNN的使用）
print("开始推理测试...")
predictions = model.predict(dummy_images)

print("推理完成！")
print(f"预测结果形状: {predictions.shape}")
print(f"前5个样本的预测类别: {np.argmax(predictions[:5], axis=1)}")

# 验证模型可以正常训练（可选）
print("\n开始训练测试...")
model.fit(dummy_images, dummy_labels, epochs=1, verbose=0)
print("训练测试完成！")

print("cudnn_cnn_infer64_8.dll 应该已经成功加载并运行")