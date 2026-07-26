import pathlib

import numpy
import tensorflow
import matplotlib.pyplot
import sklearn.metrics

# 路径信息
当前路径   = pathlib.Path(__file__).absolute().parent
数据集路径 = 当前路径 / "rawdata"
输出路径   = 当前路径 / "output"
print("数据集：")
for 路径 in (当前路径 / "photos").iterdir():
	print("\t" + 路径.name)

# 分类
所有物种名称 = ["sparrow", "magpie"]
所有划分类别 = ["train", "val"]

所有gpu物理设备 = tensorflow.config.experimental.list_physical_devices("GPU")

for gpu设备 in 所有gpu物理设备:
	tensorflow.config.experimental.set_memory_growth(gpu设备, True)

# 参数设置
图片大小     = (224, 224)
单批图片数量 = 32
轮数         = 10

# 数据增强配置
训练集数据增强配置 = tensorflow.keras.preprocessing.image.ImageDataGenerator(
	preprocessing_function = tensorflow.keras.applications.vgg16.preprocess_input,  #预处理函数
	rotation_range         = 20,
	width_shift_range      = 0.2,
	height_shift_range     = 0.2,
	horizontal_flip        = True,
	shear_range            = 0.2
)

验证集数据增强配置 = tensorflow.keras.preprocessing.image.ImageDataGenerator(
	preprocessing_function = tensorflow.keras.applications.vgg16.preprocess_input
)

# 生成数据流
#训练集
训练集数据流对象 = 训练集数据增强配置.flow_from_directory(
	str(数据集路径 / "train"),
	target_size = 图片大小,
	batch_size  = 单批图片数量,
	class_mode  = "categorical",
	classes     = 所有物种名称,
	shuffle     = True
)

# 测试集
验证集数据流对象 = 验证集数据增强配置.flow_from_directory(
	str(数据集路径 / "val"),
	target_size = 图片大小,
	batch_size  = 单批图片数量,
	class_mode  = "categorical",
	classes     = 所有物种名称,
	shuffle     = False
)

# 检查类别映射
print("类别索引:", 训练集数据流对象.class_indices)

# 构建模型
基础模型 = tensorflow.keras.applications.VGG16(
	weights     = "imagenet",
	include_top = False,
	input_shape = 图片大小 + (3,)
)
基础模型.trainable = False  # 冻结卷积层，只修改顶层
# 自定义顶层，其中添加Dropout层
模型 = tensorflow.keras.models.Sequential(
	[
		基础模型,
		tensorflow.keras.layers.Flatten(),
		tensorflow.keras.layers.Dense(256, activation="relu"),
		tensorflow.keras.layers.Dropout(0.3),    #随机减少神经元连接，缓解过拟合
		tensorflow.keras.layers.Dense(2, activation="softmax")  #2个类别
	]
)
# 编译模型
模型.compile(
	optimizer = "adam", #优化器
	loss      = "categorical_crossentropy",   #交叉熵损失函数
	metrics   = [
		"accuracy"
	]
)

# 训练模型
训练历史 = 模型.fit(
	训练集数据流对象,    #训练集
	steps_per_epoch  = 训练集数据流对象.samples // 训练集数据流对象.batch_size,
	epochs           = 轮数,  #迭代次数
	validation_data  = 验证集数据流对象,   #测试集
	validation_steps = 验证集数据流对象.samples // 验证集数据流对象.batch_size
)

# 保存模型
输出路径.mkdir(exist_ok = True)
模型.save(输出路径 / "two_class_vgg16.keras")


##  # 报错
##  VGG16层权重数据 = 模型.layers[1].get_weights()  # 假设VGG16是第二个层
##  
##  matplotlib.pyplot.figure(figsize=(10,10))
##  for i in range(16):
##  	matplotlib.pyplot.subplot(4,4,i+1)
##  	matplotlib.pyplot.imshow(VGG16层权重数据[:,:,:,i].mean(axis=-1), cmap="viridis")
##  	matplotlib.pyplot.axis("off")
##  matplotlib.pyplot.show()

# 生成预测结果
预测结果         = 模型.predict(验证集数据流对象)
预测结果分类判定 = numpy.argmax(预测结果, axis = 1)

# 分类报告
print(sklearn.metrics.classification_report(验证集数据流对象.classes, 预测结果分类判定))

# 混淆矩阵
sklearn.metrics.ConfusionMatrixDisplay.from_predictions(
	验证集数据流对象.classes,
	预测结果分类判定,
	display_labels = ["sparrow", "magpie"],
	cmap           = "Blues"
)
matplotlib.pyplot.show()

# 训练结果
matplotlib.pyplot.figure(figsize=(10, 6))
matplotlib.pyplot.subplot(1, 2, 1)
matplotlib.pyplot.plot(训练历史.history["accuracy"], label="Train Accuracy")
matplotlib.pyplot.plot(训练历史.history["val_accuracy"], label="Val Accuracy")
matplotlib.pyplot.title("Accuracy Curve")
matplotlib.pyplot.legend()

matplotlib.pyplot.subplot(1,2,2)
matplotlib.pyplot.plot(训练历史.history["loss"], label="Train Loss")
matplotlib.pyplot.plot(训练历史.history["val_loss"], label="Val Loss")
matplotlib.pyplot.title("Loss Curve")
matplotlib.pyplot.legend()
matplotlib.pyplot.show()

