import os
import cv2
import random
import pathlib

import numpy
import tensorflow
import matplotlib.pyplot

# 路径信息
当前路径     = pathlib.Path(__file__).absolute().parent
数据集路径   = 当前路径 / "rawdata"
输出路径     = 当前路径 / "output"
所有物种名称 = ["sparrow", "magpie"]

for gpu设备 in tensorflow.config.experimental.list_physical_devices("GPU"):
	tensorflow.config.experimental.set_memory_growth(gpu设备, True)

# 参数设置
图片大小     = (224, 224)

# 可视化第一个卷积层的滤波器
模型 = tensorflow.keras.models.load_model(输出路径 / "two_class_vgg16.keras")

# 定义预测函数
def 预测(模型, 图片路径, show_image = True):
	# 载入待预测图片并预处理
	图片 =  tensorflow.keras.preprocessing.image.load_img(
		图片路径,
		target_size = (224, 224)
	)
	预处理图片 = tensorflow.keras.preprocessing.image.img_to_array(图片)
	预处理图片 = numpy.expand_dims(预处理图片, axis=0)
	预处理图片 = tensorflow.keras.applications.vgg16.preprocess_input(预处理图片)
	#预处理图片 = pred_datagen.flow()
	# 利用已训练的模型进行预测
	预测输出 = 模型.predict(预处理图片)
	置信度 = numpy.max(预测输出[0])  #置信度取最大值
	预测结果 = numpy.argmax(预测输出[0])  #预测结果
	# 输出图片结果
	if show_image:
		matplotlib.pyplot.imshow(图片)
		matplotlib.pyplot.title("species: {}".format(所有物种名称[预测结果]))
		matplotlib.pyplot.axis("off")
		matplotlib.pyplot.show()
	#返回预测结果和置信度
	return 预测结果, 置信度


预测图片 = random.sample(list((当前路径 / "photos").iterdir()), 1)[0]
类编号, 置信度 = 预测(模型, 预测图片)

#输出文字结果
print("预测结果：{}（置信度：{:.2%}）".format(所有物种名称[类编号], 置信度))
