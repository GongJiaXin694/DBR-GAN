# coding:utf-8
# encoding='gbk'
import argparse
import sys
import math
#import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
import numpy as np
import glob
import cv2
import time
from image_reader import *
from net import *

parser = argparse.ArgumentParser(description='')

parser.add_argument("--test_picture_path", default='/home/ps/data/code/lzb/DSR-GAN/CJLQ/', help="path of test datas.")  #
parser.add_argument("--test_label_path", default='/home/ps/data/code/lzb/DSR-GAN/CJuse1/', help="path of test datas.")  # 
parser.add_argument("--image_size", type=int, default=256, help="load image size")  # 
parser.add_argument("--test_picture_format", default='.png', help="format of test pictures.")  # 
parser.add_argument("--test_label_format", default='.png', help="format of test labels.")  # 
parser.add_argument("--snapshots", default='./snapshots/train/DBR-GAN', help="Path of Snapshots")  # 
parser.add_argument("--out_dir", default='./train_out/test/CJ_J/', help="Output Folder")  # 

args = parser.parse_args()  # 


def cv_inv_proc(img):  # 
    img_rgb = (img + 1.) * 127.5
    return img_rgb.astype(np.float32)  # 


def get_write_picture(picture, gen_label, label, height, width):  # 
    picture_image = cv_inv_proc(picture)  # 
    gen_label_image = cv_inv_proc(gen_label[0])  # 
    label_image = cv_inv_proc(label)  # 
    inv_picture_image = cv2.resize(picture_image, (width, height))  #
    inv_gen_label_image = cv2.resize(gen_label_image, (width, height))  # 
    inv_label_image = cv2.resize(label_image, (width, height))  # 
    output = np.concatenate((inv_picture_image, inv_gen_label_image, inv_label_image), axis=1)  # 
    return output


def main():
    if not os.path.exists(args.out_dir):  # 
        os.makedirs(args.out_dir)

    test_picture_list = glob.glob(os.path.join(args.test_picture_path, "*"))  # 
    test_picture = tf.placeholder(tf.float32, shape=[1, 256, 256, 3], name='test_picture')  # 

    gen_label = generator(image=test_picture, gf_dim=64, reuse=False, name='generator')  # 

    restore_var = [v for v in tf.global_variables() if 'generator' in v.name]  # 

    config = tf.ConfigProto()
    config.gpu_options.allow_growth = True  # 
    sess = tf.Session(config=config)  # 

    saver = tf.train.Saver(var_list=restore_var, max_to_keep=1)  # 
    checkpoint = tf.train.latest_checkpoint(args.snapshots)  # 
    saver.restore(sess, checkpoint)  # 

    start = time.clock()
    for step in range(len(test_picture_list)):
        picture_name, _ = os.path.splitext(os.path.basename(test_picture_list[step]))  # 
        # ®½
        picture_resize, label_resize, picture_height, picture_width = ImageReader(file_name=picture_name,
                                                                                  picture_path=args.test_picture_path,
                                                                                  label_path=args.test_label_path,
                                                                                  picture_format=args.test_picture_format,
                                                                                  label_format=args.test_label_format,
                                                                                  size=args.image_size)
        batch_picture = np.expand_dims(np.array(picture_resize).astype(np.float32), axis=0)  # 
        feed_dict = {test_picture: batch_picture}  # 
        gen_label_value = sess.run(gen_label, feed_dict=feed_dict)  # 
        write_image = get_write_picture(picture_resize, gen_label_value, label_resize, picture_height,
                                        picture_width)  # 
        write_image_name = args.out_dir + picture_name + ".png"  # 
        cv2.imwrite(write_image_name, write_image)  # 
        print('step {:d}'.format(step))
    end = time.clock()
    print(str(end - start))


if __name__ == '__main__':
    main()