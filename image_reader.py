# coding: utf-8
# encoding='gbk'
import os
import numpy as np
#import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import cv2



def ImageReader(file_name, picture_path, label_path, picture_format=".png", label_format=".png", size=256):
    picture_name = picture_path + file_name + picture_format  # 
    label_name = label_path + file_name + label_format  # 
    print(picture_name)
    picture = cv2.imread(picture_name, 1)  # 
    label = cv2.imread(label_name, 1)  #­¾
    height = picture.shape[0]  # 
    width = picture.shape[1]  # 
    picture_resize_t = cv2.resize(picture, (size, size))  # 
    picture_resize = picture_resize_t / 127.5 - 1.  # 
    label_resize_t = cv2.resize(label, (size, size))  # 
    label_resize = label_resize_t / 127.5 - 1.  # 
    return picture_resize, label_resize, height, width  # 