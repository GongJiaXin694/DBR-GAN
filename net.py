# coding: utf-8
# encoding='gbk'
import cv2
import numpy as np
#import tensorflow as tf
import tensorflow.compat.v1 as tf
tf.disable_v2_behavior()
#import tensorflow.contrib as tf_contrib
import matplotlib.pyplot as plt
import math
import time
# from ops import *
from utils import *
#from tensorflow.contrib.data import prefetch_to_device, shuffle_and_repeat, map_and_batch
#import tensorflow.contrib.slim as slim 
import tf_slim as slim

#from tensorflow.contrib.slim import arg_scope 
from tf_slim import arg_scope


def make_var(name, shape, trainable=True):
    return tf.get_variable(name, shape, trainable=trainable)
    #print(trainable)


def conv2d(input_, output_dim, kernel_size, stride, padding="SAME", name="conv2d", biased=False):
    input_dim = input_.get_shape()[-1]
    with tf.variable_scope(name):
        kernel = make_var(name='weights', shape=[kernel_size, kernel_size, input_dim, output_dim])
        output = tf.nn.conv2d(input_, kernel, [1, stride, stride, 1], padding=padding)
        if biased:
            biases = make_var(name='biases', shape=[output_dim])
            output = tf.nn.bias_add(output, biases)
        return output



def atrous_conv2d(input_, output_dim, kernel_size, dilation, padding="SAME", name="atrous_conv2d", biased=False):
    input_dim = input_.get_shape()[-1]
    with tf.variable_scope(name):
        kernel = make_var(name='weights', shape=[kernel_size, kernel_size, input_dim, output_dim])
        output = tf.nn.atrous_conv2d(input_, kernel, dilation, padding=padding)
        if biased:
            biases = make_var(name='biases', shape=[output_dim])
            output = tf.nn.bias_add(output, biases)
        return output



def deconv2d(input_, output_dim, kernel_size, stride, padding="SAME", name="deconv2d"):
    input_dim = input_.get_shape()[-1]
    input_height = int(input_.get_shape()[1])
    input_width = int(input_.get_shape()[2])
    with tf.variable_scope(name):
        kernel = make_var(name='weights', shape=[kernel_size, kernel_size, output_dim, input_dim])
        output = tf.nn.conv2d_transpose(input_, kernel, [1, input_height * 2, input_width * 2, output_dim],
                                        [1, 2, 2, 1], padding="SAME")
        return output



def relu(input_, name="relu"):
    return tf.nn.relu(input_, name=name)



def avg_pooling(input_, kernel_size, stride, padding="SAME"):
    return tf.nn.avg_pool(input_, ksize=[1, kernel_size, kernel_size, 1], strides=[1, stride, stride, 1],
                          padding=padding, )


'''
def CALayer(self, channel):
    self.avg_pool = tf.nn.AdaptiveAvgPool2d(1)
    self.ca = tf.keras.Sequential(
        tf.nn.conv2d(channel, channel // 8, 1, padding=0, bias=True),
        tf.nn.relu(inplace=True),
        tf.nn.conv2d(channel // 8, channel, 1, padding=0, bias=True),
        tf.nn.sigmoid()
        )
    def forward(self, x):
        y = self.avg_pool(x)
        y = self.ca(y)
        return x * y'''


def CALayer(x, ch, sn=False, scope='CA'):
    with tf.variable_scope(scope):
        batch_size, height, width, num_ch = x.get_shape().as_list()
        f1 = max_pooling(x)
        f1 = conv(f1, ch // 8, kernel=1, stride=1, sn=sn, scope='f11_conv')  # [bs, h, w, c']
        f1 = relu(f1)
        f1 = conv(f1, ch, kernel=1, stride=1, sn=sn, scope='f111_conv')
        f2 = avg_pooling(x, kernel_size=3, stride=1, padding="SAME")
        f2 = conv(f2, ch // 8, kernel=1, stride=1, sn=sn, scope='f2_conv')
        f2 = relu(f2)
        f2 = conv(f2, ch, kernel=1, stride=1, sn=sn, scope='f22_conv')
        f = f1 + f2
        f = tf.sigmoid(f)
        x = x * f
        return x


def SALayer(x, ch, sn=False, scope='SA'):
    with tf.variable_scope(scope):
        batch_size, height, width, num_ch = x.get_shape().as_list()
        f1 = max_pooling(x)
        f2 = avg_pooling(x, kernel_size=3, stride=1, padding="SAME")
        f = tf.concat([f1, f2], 3)
        f = conv(f, ch, kernel=7, stride=1, sn=sn, scope='f1111_conv')
        f = tf.sigmoid(f)
        x = x * f
        return x

weight_init = tf.keras.initializers.glorot_normal()#tf_contrib.layers.xavier_initializer()
weight_regularizer = None
weight_regularizer_fully = None


def spectral_norm(w, iteration=1):
    w_shape = w.shape.as_list()
    w = tf.reshape(w, [-1, w_shape[-1]])

    u = tf.get_variable("u", [1, w_shape[-1]], initializer=tf.random_normal_initializer(), trainable=False)

    u_hat = u
    v_hat = None
    for i in range(iteration):
        """
        power iteration
        Usually iteration = 1 will be enough
        """
        v_ = tf.matmul(u_hat, tf.transpose(w))
        v_hat = tf.nn.l2_normalize(v_)

        u_ = tf.matmul(v_hat, w)
        u_hat = tf.nn.l2_normalize(u_)

    u_hat = tf.stop_gradient(u_hat)
    v_hat = tf.stop_gradient(v_hat)

    sigma = tf.matmul(tf.matmul(v_hat, w), tf.transpose(u_hat))

    with tf.control_dependencies([u.assign(u_hat)]):
        w_norm = w / sigma
        w_norm = tf.reshape(w_norm, w_shape)

    return w_norm


def conv(x, channels, kernel, stride=2, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_0'):
    with tf.variable_scope(scope):
        if pad > 0:
            h = x.get_shape().as_list()[1]
            if h % stride == 0:
                pad = pad * 2
            else:
                pad = max(kernel - (h % stride), 0)

            pad_top = pad // 2
            pad_bottom = pad - pad_top
            pad_left = pad // 2
            pad_right = pad - pad_left

            if pad_type == 'zero':
                x = tf.pad(x, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]])
            if pad_type == 'reflect':
                x = tf.pad(x, [[0, 0], [pad_top, pad_bottom], [pad_left, pad_right], [0, 0]], mode='REFLECT')

        if sn:
            w = tf.get_variable("kernel", shape=[kernel, kernel, x.get_shape()[-1], channels], initializer=weight_init,
                                regularizer=weight_regularizer)
            x = tf.nn.conv2d(input=x, filter=spectral_norm(w),
                             strides=[1, stride, stride, 1], padding='VALID')
            if use_bias:
                bias = tf.get_variable("bias", [channels], initializer=tf.constant_initializer(0.0))
                x = tf.nn.bias_add(x, bias)

        else:
            x = tf.layers.conv2d(inputs=x, filters=channels,
                                 kernel_size=kernel, kernel_initializer=weight_init,
                                 kernel_regularizer=weight_regularizer,
                                 strides=stride, use_bias=use_bias)

        return x


def flatten(x):
    return tf.layers.flatten(x)


def hw_flatten(x):
    return tf.reshape(x, shape=[x.shape[0], -1, x.shape[-1]])


def max_pooling(x):
    return tf.layers.max_pooling2d(x, pool_size=2, strides=2, padding='SAME')



def batch_norm(input_, name="batch_norm"):
    with tf.variable_scope(name):
        input_dim = input_.get_shape()[-1]
        scale = tf.get_variable("scale", [input_dim],
                                initializer=tf.random_normal_initializer(1.0, 0.02, dtype=tf.float32))
        offset = tf.get_variable("offset", [input_dim], initializer=tf.constant_initializer(0.0))
        mean, variance = tf.nn.moments(input_, axes=[1, 2], keep_dims=True)
        epsilon = 1e-5
        inv = tf.rsqrt(variance + epsilon)
        normalized = (input_ - mean) * inv
        output = scale * normalized + offset
        return output



def lrelu(x, leak=0.2, name="lrelu"):
    return tf.maximum(x, leak * x)


def attention(x, ch, sn=False, scope='attention', reuse=False):
    with tf.variable_scope(scope, reuse=reuse):
        f = conv(x, ch // 8, kernel=1, stride=1, sn=sn, scope='f_conv')  # [bs, h, w, c']
        g = conv(x, ch // 8, kernel=1, stride=1, sn=sn, scope='g_conv')  # [bs, h, w, c']
        h = conv(x, ch, kernel=1, stride=1, sn=sn, scope='h_conv')  # [bs, h, w, c]

        # N = h * w
        s = tf.matmul(hw_flatten(g), hw_flatten(f), transpose_b=True)  # # [bs, N, N]

        beta = tf.nn.softmax(s, axis=-1)  # attention map

        o = tf.matmul(beta, hw_flatten(h))  # [bs, N, C]
        gamma = tf.get_variable("gamma", [1], initializer=tf.constant_initializer(0.0))

        o = tf.reshape(o, shape=x.shape)  # [bs, h, w, C]
        x = gamma * o + x

    return x


def google_attention(x, channels, sn=False, scope='attention'):
    with tf.variable_scope(scope):
        batch_size, height, width, num_channels = x.get_shape().as_list()
        f = conv(x, channels // 8, kernel=1, stride=1, sn=sn, scope='f_conv')  # [bs, h, w, c']
        f = max_pooling(f)

        g = conv(x, channels // 8, kernel=1, stride=1, sn=sn, scope='g_conv')  # [bs, h, w, c']

        h = conv(x, channels // 2, kernel=1, stride=1, sn=sn, scope='h_conv')  # [bs, h, w, c]
        h = max_pooling(h)

        # N = h * w
        s = tf.matmul(hw_flatten(g), hw_flatten(f), transpose_b=True)  # # [bs, N, N]

        beta = tf.nn.softmax(s)  # attention map

        o = tf.matmul(beta, hw_flatten(h))  # [bs, N, C]
        gamma = tf.get_variable("gamma", [1], initializer=tf.constant_initializer(0.0))

        o = tf.reshape(o, shape=[batch_size, height, width, num_channels // 2])  # [bs, h, w, C]
        o = conv(o, channels, kernel=1, stride=1, sn=sn, scope='attn_conv')
        x = gamma * o + x
        return x



def residule_block_33(input_, output_dim, kernel_size=3, stride=1, dilation=2, atrous=False, name="res"):
    if atrous:
        conv2dc0 = atrous_conv2d(input_=input_, output_dim=output_dim, kernel_size=kernel_size, dilation=dilation,
                                 name=(name + '_c0'))
        conv2dc0_norm = batch_norm(input_=conv2dc0, name=(name + '_bn0'))
        conv2dc0_relu = relu(input_=conv2dc0_norm)
        conv2dc1 = atrous_conv2d(input_=conv2dc0_relu, output_dim=output_dim, kernel_size=kernel_size,
                                 dilation=dilation, name=(name + '_c1'))
        conv2dc1_norm = batch_norm(input_=conv2dc1, name=(name + '_bn1'))
    else:
        conv2dc0 = conv2d(input_=input_, output_dim=output_dim, kernel_size=kernel_size, stride=stride,
                          name=(name + '_c0'))
        conv2dc0_norm = batch_norm(input_=conv2dc0, name=(name + '_bn0'))
        conv2dc0_relu = relu(input_=conv2dc0_norm)
        conv2dc1 = conv2d(input_=conv2dc0_relu, output_dim=output_dim, kernel_size=kernel_size, stride=stride,
                          name=(name + '_c1'))
        conv2dc1_norm = batch_norm(input_=conv2dc1, name=(name + '_bn1'))
    add_raw = input_ + conv2dc1_norm
    output = relu(input_=add_raw)
    return output

def Separator(input_, scope='Se'):
    with tf.variable_scope(scope):
        x = conv(input_, channels=64, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_00')
        x = batch_norm(input_=x, name='_bn0')
        x = tf.nn.relu(x)
        x = conv(x, channels=64, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_01')
        x = batch_norm(input_=x, name='_bn1')
        x = tf.nn.relu(x)
        x = conv(x, channels=64, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_02')
        x = batch_norm(input_=x, name='_bn2')
        x = tf.nn.tanh(x)
        x = conv(x, channels=3, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_03')
        x = tf.sigmoid(x)
        o = input_ * x
       # o = tf.multiply(input_, x)
        return o
def RDMC(input_, channels, name="rdmc_name"):
    with tf.variable_scope(name):
        x = conv(input_, channels, kernel=3, stride=2, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_00')
        x = batch_norm(input_=x, name='_bn0')
        x = tf.nn.relu(x)
        x = conv(x, channels, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_01')
        x = batch_norm(input_=x, name='_bn1')
        x = tf.nn.relu(x)
        y = conv(x, channels, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_02')
        y = batch_norm(input_=y, name='_bn2')
        y = tf.nn.tanh(y)
        y = conv(y, channels, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_03')
        y = tf.sigmoid(y)
        o = y * x + x
        # o = tf.multiply(input_, x)
        return o
def deRDMC(input_, channels, name="derdmc_name"):
    with tf.variable_scope(name):
        #x = conv(input_, channels, kernel=4, stride=2, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_00')
        x = deconv2d(input_, output_dim=channels, kernel_size=3, stride=2, name='g_k3')
        x = batch_norm(input_=x, name='_bn0')
        x = tf.nn.relu(x)
        x = conv(x, channels, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_01')
        x = batch_norm(input_=x, name='_bn1')
        x = tf.nn.relu(x)
        y = conv(x, channels, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_02')
        y = batch_norm(input_=y, name='_bn2')
        y = tf.nn.tanh(y)
        y = conv(y, channels, kernel=1, stride=1, pad=0, pad_type='zero', use_bias=True, sn=False, scope='conv_03')
        y = tf.sigmoid(y)
        o = y * x + x
        # o = tf.multiply(input_, x)
        return o






def generator(image, gf_dim=64, reuse=False, name="generator"):
    input_dim = int(image.get_shape()[-1]) 
    dropout_rate = 0.5  
    with tf.variable_scope(name):
        if reuse:
            tf.get_variable_scope().reuse_variables()
        else:
            assert tf.get_variable_scope().reuse is False

        '''
        e0 = conv(image, channels=3, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=False, scope='conv_e0')
        e0 = batch_norm(input_=e0, name=(name + '_bne0'))
        e0 = relu(e0)



        e1 = conv(e0, channels=3, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=False, scope='conv_e1')
        e1 = batch_norm(input_=c1, name=(name + '_bne1'))
        e1 = relu(c1)



        c2 = Separator(c1, scope='Se')'''
        '''
        b1 = batch_norm(conv2d(input_=c2, output_dim=gf_dim, kernel_size=3, stride=2, name='g_b1_conv'),
                        name='g_bn_b1')  # 1 128 128 64

        b2 = batch_norm(conv2d(input_=lrelu(b1), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_b2_conv'),
                        name='g_bn_b2')  # 1 64 64 128

        b3 = batch_norm(conv2d(input_=lrelu(b2), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_b3_conv'),
                        name='g_bn_b3')  # 1 32 32  256

        b4 = batch_norm(conv2d(input_=lrelu(b3), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_b4_conv'),
                        name='g_bn_b4')  # 1 16  16  512

        b5 = batch_norm(conv2d(input_=lrelu(b4), output_dim=gf_dim * 16, kernel_size=3, stride=2, name='g_b5_conv'),
                        name='g_bn_b5')  # 1 8  8  1024
        c11 = residule_block_33(input_=b5, output_dim=gf_dim * 16, atrous=False, name='g_c11')
        c22 = residule_block_33(input_=c11, output_dim=gf_dim * 16, atrous=False, name='g_c22')
        c33 = residule_block_33(input_=c22, output_dim=gf_dim * 16, atrous=False, name='g_c33')
        c44 = residule_block_33(input_=c33, output_dim=gf_dim * 16, atrous=False, name='g_c44')
        c55 = residule_block_33(input_=c44, output_dim=gf_dim * 16, atrous=False, name='g_c55')
        k1 = deconv2d(input_=tf.nn.relu(c55), output_dim=gf_dim * 8, kernel_size=3, stride=2,
                      name='g_k1')  # 1 16 16 512
        k1 = tf.nn.dropout(k1, dropout_rate)
        k1 = tf.multiply(0.2 * b4, k1)
        k1 = tf.concat([batch_norm(k1, name='g_bn_k1'), b4], 3)
        k2 = deconv2d(input_=tf.nn.relu(k1), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_k2')  # 1 32 32 256
        k2 = tf.nn.dropout(k2, dropout_rate)
        k2 = tf.multiply(0.2 * b3, k2)
        k2 = tf.concat([batch_norm(k2, name='g_bn_k2'), b3], 3)
        k3 = deconv2d(input_=tf.nn.relu(k2), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_k3')  # 1 64 64 128
        k3 = tf.nn.dropout(k3, dropout_rate)
        k3 = tf.multiply(0.2 * b2, k3)
        k3 = tf.concat([batch_norm(k3, name='g_bn_k3'), b2], 3)
        k4 = deconv2d(input_=tf.nn.relu(k3), output_dim=gf_dim, kernel_size=3, stride=2, name='g_k4')  # 1 128 128 64
        k4 = tf.multiply(0.2 * b1, k4)
        k4 = tf.concat([batch_norm(k4, name='g_bn_k4'), b1], 3)

        k5 = deconv2d(input_=tf.nn.relu(k4), output_dim=input_dim, kernel_size=3, stride=2,
                      name='g_k5')  # 1, 256, 256, 3


        b11 = batch_norm(conv2d(input_=relu(k5), output_dim=gf_dim, kernel_size=3, stride=2, name='g_b11_conv'),
                        name='g_bn_b11')  # 1 128 128 64

        b21 = batch_norm(conv2d(input_=lrelu(b11), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_b21_conv'),
                        name='g_bn_b21')  # 1 64 64 128

        b31 = batch_norm(conv2d(input_=lrelu(b21), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_b31_conv'),
                        name='g_bn_b31')  # 1 32 32  256

        b41 = batch_norm(conv2d(input_=lrelu(b31), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_b41_conv'),
                        name='g_bn_b41')  # 1 16  16  512

        b51 = batch_norm(conv2d(input_=lrelu(b41), output_dim=gf_dim * 16, kernel_size=3, stride=2, name='g_b51_conv'),
                        name='g_bn_b51')  # 1 8  8  1024
        c111 = residule_block_33(input_=b51, output_dim=gf_dim * 16, atrous=False, name='g_c111')
        c221 = residule_block_33(input_=c111, output_dim=gf_dim * 16, atrous=False, name='g_c221')
        c331 = residule_block_33(input_=c221, output_dim=gf_dim * 16, atrous=False, name='g_c331')
        c441 = residule_block_33(input_=c331, output_dim=gf_dim * 16, atrous=False, name='g_c441')
        c551 = residule_block_33(input_=c441, output_dim=gf_dim * 16, atrous=False, name='g_c551')
        k11 = deconv2d(input_=tf.nn.relu(c551), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_k11')  # 1 16 16 512
        k11 = tf.nn.dropout(k11, dropout_rate)
        k11 = tf.multiply(0.5 * b41, k11)
        k11 = tf.concat([batch_norm(k11, name='g_bn_k11'), b41], 3)
        k21 = deconv2d(input_=tf.nn.relu(k11), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_k21')  # 1 32 32 256
        k21 = tf.nn.dropout(k21, dropout_rate)
        k21 = tf.multiply(0.5 * b31, k21)
        k21 = tf.concat([batch_norm(k21, name='g_bn_k21'), b31], 3)
        k31 = deconv2d(input_=tf.nn.relu(k21), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_k31')  # 1 64 64 128
        k31 = tf.nn.dropout(k31, dropout_rate)
        k31 = tf.multiply(0.5 * b21, k31)
        k31 = tf.concat([batch_norm(k31, name='g_bn_k31'), b21], 3)
        k41 = deconv2d(input_=tf.nn.relu(k31), output_dim=gf_dim, kernel_size=3, stride=2, name='g_k41')  # 1 128 128 64
        k41 = tf.multiply(0.5 * b11, k41)
        k41 = tf.concat([batch_norm(k41, name='g_bn_k41'), b11], 3)

        k51 = deconv2d(input_=tf.nn.relu(k41), output_dim=input_dim, kernel_size=3, stride=2, name='g_k51')  # 1, 256, 256, 3
        k51 = tf.multiply(0.5 * k5, k51)

        return tf.nn.tanh(k51)
        '''
        # e0 = conv(image, channels=3, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=False, scope='conv_e0')
        # e0 = batch_norm(input_=e0, name=(name + '_bne0'))
        # e0 = relu(e0)
        #
        # e1 = conv(e0, channels=3, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=False, scope='conv_e1')
        # e1 = batch_norm(input_=e1, name=(name + '_bne1'))
        # e1 = relu(e1)
        # c0 = Separator(e1, scope='Se')
        
        c1 = RDMC(image, channels=64, name="rdmc_1")   # 1 128 128 64
        c2 = RDMC(c1, channels=128, name="rdmc_2")  # 1 64 64 128
        c3 = RDMC(c2, channels=256, name="rdmc_3")  # 1 32 32 256
        c4 = RDMC(c3, channels=512, name="rdmc_4")  # 1 16 16 512
        c5 = RDMC(c4, channels=512, name="rdmc_5")  # 1 8  8 512
        c6 = RDMC(c5, channels=512, name="rdmc_6")  # 1 4  4 512
        c7 = RDMC(c6, channels=512, name="rdmc_7")  # 1 2  2  512
        c8 = RDMC(c7, channels=512, name="rdmc_8")  # 1 1  1  512

        k1 = deRDMC(c8, channels=512, name="derdmc_1")  #1 2 2 512
        k1 = tf.nn.dropout(k1, dropout_rate)
        k1 = tf.concat([k1, c7], 3)
        k2 = deRDMC(k1, channels=512, name="derdmc_2")  # 1 4 4 512
        k2 = tf.nn.dropout(k2, dropout_rate)
        k2 = tf.concat([k2, c6], 3)
        k3 = deRDMC(k2, channels=512, name="derdmc_3")  # 1 8 8 512
        k3 = tf.nn.dropout(k3, dropout_rate)
        k3 = tf.concat([k3, c5], 3)
        k4 = deRDMC(k3, channels=512, name="derdmc_4")  # 1 16 16 512
        k4 = tf.nn.dropout(k4, dropout_rate)
        k4 = tf.concat([k4, c4], 3)
        k5 = deRDMC(k4, channels=256, name="derdmc_5")  # 1 32 32 256
        k5 = tf.nn.dropout(k5, dropout_rate)
        k5 = tf.concat([k5, c3], 3)
        k6 = deRDMC(k5, channels=128, name="derdmc_6")  # 1 64 64 128
        k6 = tf.nn.dropout(k6, dropout_rate)
        k6 = tf.concat([k6, c2], 3)
        k7 = deRDMC(k6, channels=64, name="derdmc_7")  # 1 128 128 64
        k7 = tf.nn.dropout(k7, dropout_rate)
        k7 = tf.concat([k7, c1], 3)
        k8 = deRDMC(k7, channels=3, name="derdmc_8")   # 1 256 256 3

      
        # c11 = RDMC(c0, channels=64, name="rdmc_11")  # 1 128 128 64
        # c21 = RDMC(c11, channels=128, name="rdmc_21")  # 1 64 64 128
        # c31 = RDMC(c21, channels=256, name="rdmc_31")  # 1 32 32 256
        # c41 = RDMC(c31, channels=512, name="rdmc_41")  # 1 16 16 512
        # c51 = RDMC(c41, channels=512, name="rdmc_51")  # 1 8  8 512
        # c61 = RDMC(c51, channels=512, name="rdmc_61")  # 1 4  4 512
        # c71 = RDMC(c61, channels=512, name="rdmc_71")  # 1 2  2  512
        # c81 = RDMC(c71, channels=512, name="rdmc_81")  # 1 1  1  512
        #
        # k11 = deRDMC(c81, channels=512, name="derdmc_11")  # 1 2 2 512
        # k11 = tf.nn.dropout(k11, dropout_rate)
        # k11 = tf.concat([k11, c71], 3)
        # k21 = deRDMC(k11, channels=512, name="derdmc_21")  # 1 4 4 512
        # k21 = tf.nn.dropout(k21, dropout_rate)
        # k21 = tf.concat([k21, c61], 3)
        # k31 = deRDMC(k21, channels=512, name="derdmc_31")  # 1 8 8 512
        # k31 = tf.nn.dropout(k31, dropout_rate)
        # k31 = tf.concat([k31, c51], 3)
        # k41 = deRDMC(k31, channels=512, name="derdmc_41")  # 1 16 16 512
        # k41 = tf.nn.dropout(k41, dropout_rate)
        # k41 = tf.concat([k41, c41], 3)
        # k51 = deRDMC(k41, channels=256, name="derdmc_51")  # 1 32 32 256
        # k51 = tf.nn.dropout(k51, dropout_rate)
        # k51 = tf.concat([k51, c31], 3)
        # k61 = deRDMC(k51, channels=128, name="derdmc_61")  # 1 64 64 128
        # k61 = tf.nn.dropout(k61, dropout_rate)
        # k61 = tf.concat([k61, c21], 3)
        # k71 = deRDMC(k61, channels=64, name="derdmc_71")  # 1 128 128 64
        # k71 = tf.nn.dropout(k71, dropout_rate)
        # k71 = tf.concat([k71, c11], 3)
        # k81 = deRDMC(k71, channels=3, name="derdmc_81")  # 1 256 256 3

        # ¦[1, 128, 128, 64]
        e1 = batch_norm(conv2d(input_=image, output_dim=gf_dim, kernel_size=3, stride=2, name='g_e1_conv'),
                        name='g_bn_e1')
        # ¦[1, 64, 64, 128]
        e2 = batch_norm(conv2d(input_=lrelu(e1), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_e2_conv'),
                        name='g_bn_e2')
        # ¦[1, 32, 32, 256]
        e3 = batch_norm(conv2d(input_=lrelu(e2), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_e3_conv'),
                        name='g_bn_e3')
        # ¦[1, 16, 16, 512]
        e4 = batch_norm(conv2d(input_=lrelu(e3), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_e4_conv'),
                        name='g_bn_e4')

        # a1=google_attention(e4, channels=512, scope='self_attention')

        # ¦[1, 8, 8, 512]
        e5 = batch_norm(conv2d(input_=lrelu(e4), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_e5_conv'),
                        name='g_bn_e5')

        # ¦[1, 4, 4, 512]
        e6 = batch_norm(conv2d(input_=lrelu(e5), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_e6_conv'),
                        name='g_bn_e6')
        # ¦[1, 2, 2, 512]
        e7 = batch_norm(conv2d(input_=lrelu(e6), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_e7_conv'),
                        name='g_bn_e7')
        # ¦[1, 1, 1, 512]
        e8 = batch_norm(conv2d(input_=lrelu(e7), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_e8_conv'),
                        name='g_bn_e8')
        r11 = residule_block_33(input_=e8, output_dim=gf_dim * 8, atrous=False, name='g_r11')
        r22 = residule_block_33(input_=r11, output_dim=gf_dim * 8, atrous=False, name='g_r22')
        r33 = residule_block_33(input_=r22, output_dim=gf_dim * 8, atrous=False, name='g_r33')
        r44 = residule_block_33(input_=r33, output_dim=gf_dim * 8, atrous=False, name='g_r44')
        r55 = residule_block_33(input_=r44, output_dim=gf_dim * 8, atrous=False, name='g_r55')
        r66 = residule_block_33(input_=r55, output_dim=gf_dim * 8, atrous=False, name='g_r66')
        # [1, 2, 2, 512]
        d1 = deconv2d(input_=tf.nn.relu(r66), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_d1')
        d1 = tf.nn.dropout(d1, dropout_rate)  # 
        d1 = tf.concat([batch_norm(d1, name='g_bn_d1'), e7], 3)
        # [1, 4, 4, 512]
        d2 = deconv2d(input_=tf.nn.relu(d1), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_d2')
        d2 = tf.nn.dropout(d2, dropout_rate)  # 
        d2 = tf.concat([batch_norm(d2, name='g_bn_d2'), e6], 3)
        # [1, 8, 8, 512]
        d3 = deconv2d(input_=tf.nn.relu(d2), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_d3')
        d3 = tf.nn.dropout(d3, dropout_rate)  # 
        d3 = tf.concat([batch_norm(d3, name='g_bn_d3'), e5], 3)
        # [1, 16, 16, 512]
        d4 = deconv2d(input_=tf.nn.relu(d3), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_d4')
        d4 = tf.concat([batch_norm(d4, name='g_bn_d4'), e4], 3)

        # [1, 32, 32, 256]
        d5 = deconv2d(input_=tf.nn.relu(d4), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_d5')
        d5 = tf.concat([batch_norm(d5, name='g_bn_d5'), e3], 3)
        # [1, 64, 64, 128]
        d6 = deconv2d(input_=tf.nn.relu(d5), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_d6')
        d6 = tf.concat([batch_norm(d6, name='g_bn_d6'), e2], 3)
        # [1, 128, 128, 64]
        d7 = deconv2d(input_=tf.nn.relu(d6), output_dim=gf_dim, kernel_size=3, stride=2, name='g_d7')
        d7 = tf.concat([batch_norm(d7, name='g_bn_d7'), e1], 3)
        # [1, 256, 256, 3]
        d8 = deconv2d(input_=tf.nn.relu(d7), output_dim=input_dim, kernel_size=3, stride=2, name='g_d8')

#####################################################
        k9 = tf.concat([k8, d8], 3)
        #k9 = tf.concat([0.3*k8, 0.7*d8], 3)  #concat
        #k9 = tf.concat([0.7*k8, 0.3*d8], 3)  #concat1
        #k9 = 0.7 * d8 + 0.3 * k8
#####################################################
        b0 = conv(k9, channels=64, kernel=3, stride=1, pad=1, pad_type='zero', use_bias=True, sn=False, scope='conv_b0')
        b0 = batch_norm(input_=b0, name='_bn0')
        b0 = tf.nn.relu(b0)       # 1 256 256 64
        c111 = RDMC(b0, channels=64, name="rdmc_111")  # 1 128 128 64
        c211 = RDMC(c111, channels=128, name="rdmc_211")  # 1 64 64 128
        c311 = RDMC(c211, channels=256, name="rdmc_311")  # 1 32 32 256
        c411 = RDMC(c311, channels=512, name="rdmc_411")  # 1 16 16 512
        c511 = RDMC(c411, channels=512, name="rdmc_511")  # 1 8  8 512
        c11 = residule_block_33(input_=c511, output_dim=gf_dim * 8, atrous=False, name='g_c11')
        c22 = residule_block_33(input_=c11, output_dim=gf_dim * 8, atrous=False, name='g_c22')
        c33 = residule_block_33(input_=c22, output_dim=gf_dim * 8, atrous=False, name='g_c33')
        c44 = residule_block_33(input_=c33, output_dim=gf_dim * 8, atrous=False, name='g_c44')
        c55 = residule_block_33(input_=c44, output_dim=gf_dim * 8, atrous=False, name='g_c55')
        c66 = residule_block_33(input_=c55, output_dim=gf_dim * 8, atrous=False, name='g_c66')
        # [1, 16, 16, 512]
        d41 = deconv2d(input_=tf.nn.relu(c66), output_dim=gf_dim * 8, kernel_size=3, stride=2, name='g_d41')
        d41 = tf.concat([batch_norm(d41, name='g_bn_d41'), c411], 3)

        # [1, 32, 32, 256]
        d51 = deconv2d(input_=tf.nn.relu(d41), output_dim=gf_dim * 4, kernel_size=3, stride=2, name='g_d51')
        d51 = tf.concat([batch_norm(d51, name='g_bn_d51'), c311], 3)
        # [1, 64, 64, 128]
        d61 = deconv2d(input_=tf.nn.relu(d51), output_dim=gf_dim * 2, kernel_size=3, stride=2, name='g_d61')
        d61 = tf.concat([batch_norm(d61, name='g_bn_d61'), c211], 3)
        # [1, 128, 128, 64]
        d71 = deconv2d(input_=tf.nn.relu(d61), output_dim=gf_dim, kernel_size=3, stride=2, name='g_d71')
        d71 = tf.concat([batch_norm(d71, name='g_bn_d71'), c111], 3)
        # [1, 256, 256, 3]
        d81 = deconv2d(input_=tf.nn.relu(d71), output_dim=input_dim, kernel_size=3, stride=2, name='g_d81')
        # b0 = conv(k9, channels=64, kernel=7, stride=1, pad=3, pad_type='zero', use_bias=True, sn=False, scope='conv_b0')
        # b0 = batch_norm(input_=b0, name='_bn0')
        # b0 = tf.nn.relu(b0)       # 1 256 256 64
        # b1 = conv(b0, channels=128, kernel=4, stride=2, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_b1')
        # b1 = batch_norm(input_=b1, name='_bn1')
        # b1 = tf.nn.relu(b1)       # 1 128 128 128
        # b2 = conv(b1, channels=256, kernel=4, stride=2, pad=1, pad_type='zero', use_bias=True, sn=True, scope='conv_b2')
        # b2 = batch_norm(input_=b2, name='_bn2')
        # b2 = tf.nn.relu(b2)       # 1  64 64  256
        # c11 = residule_block_33(input_=b2, output_dim=gf_dim * 4, atrous=False, name='g_c11')
        # c22 = residule_block_33(input_=c11, output_dim=gf_dim * 4, atrous=False, name='g_c22')
        # c33 = residule_block_33(input_=c22, output_dim=gf_dim * 4, atrous=False, name='g_c33')
        # c44 = residule_block_33(input_=c33, output_dim=gf_dim * 4, atrous=False, name='g_c44')
        # c55 = residule_block_33(input_=c44, output_dim=gf_dim * 4, atrous=False, name='g_c55')
        # c66 = residule_block_33(input_=c55, output_dim=gf_dim * 4, atrous=False, name='g_c66')
        # d01 = deconv2d(c66, output_dim=gf_dim * 2, kernel_size=4, stride=2, name='g_d01')   # 1 128 128 128
        # d01 = batch_norm(input_=d01, name='_dn0')
        # d01 = tf.nn.relu(d01)
        # d11 = deconv2d(d01, output_dim=gf_dim * 4, kernel_size=4, stride=2, name='g_d11')    # 1 256 256 256
        # d11 = tf.nn.dropout(d11, dropout_rate)  # 
        # d11 = batch_norm(input_=d11, name='_dn11')
        # d11 = tf.nn.relu(d11)
        # # d21 = deconv2d(d11, output_dim=gf_dim, kernel_size=7, stride=2, name='g_d21') # 1 256 256 64
        # # d21 = tf.nn.dropout(d21, dropout_rate)  # 
        # # d21 = batch_norm(input_=d21, name='_dn21')
        # # d21 = tf.nn.relu(d21)
        # d21 = conv(d11, channels=3, kernel=7, stride=1, pad=3, pad_type='zero', use_bias=True, sn=False, scope='conv_d21')
        return tf.nn.tanh(d81)  # 1 256 256 3


# 
def discriminator(image, targets, df_dim=64, reuse=False, name="discriminator"):
    with tf.variable_scope(name):
        if reuse:
            tf.get_variable_scope().reuse_variables()
        else:
            assert tf.get_variable_scope().reuse is False
        dis_input = tf.concat([image, targets], 3)
        # : 1*128*128*64
        h0 = lrelu(conv2d(input_=dis_input, output_dim=df_dim, kernel_size=3, stride=2, name='d_h0_conv'))
        # : 1*64*64*128
        h1 = lrelu(batch_norm(conv2d(input_=h0, output_dim=df_dim * 2, kernel_size=3, stride=2, name='d_h1_conv'),
                              name='d_bn1'))
        # : 1*32*32*256
        h2 = lrelu(batch_norm(conv2d(input_=h1, output_dim=df_dim * 4, kernel_size=3, stride=2, name='d_h2_conv'),
                              name='d_bn2'))
        # : 1*32*32*512
        h3 = lrelu(batch_norm(conv2d(input_=h2, output_dim=df_dim * 8, kernel_size=3, stride=1, name='d_h3_conv'),
                              name='d_bn3'))
        # : 1*32*32*1

        # c1 = RDMC(dis_input, channels=64, name="rdmc_1")  # 1 128 128 64
        # c2 = RDMC(c1, channels=128, name="rdmc_2")  # 1 64 64 128
        # c3 = RDMC(c2, channels=256, name="rdmc_3")  # 1 32 32 256
        # h3 = lrelu(batch_norm(conv2d(input_=c3, output_dim=df_dim * 8, kernel_size=3, stride=1, name='d_h3_conv'),
        #                       name='d_bn3'))     # 1 32 32 512
        # c4 = RDMC(c3, channels=512, name="rdmc_4")  # 1 16 16 512
        # c5 = RDMC(c4, channels=512, name="rdmc_5")  # 1 8  8 512
        # c6 = RDMC(c5, channels=512, name="rdmc_6")  # 1 4  4 512
        # c7 = RDMC(c6, channels=512, name="rdmc_7")  # 1 2  2  512
        # c8 = RDMC(c7, channels=512, name="rdmc_8")  # 1 1  1  512
        a3 = google_attention(h3, channels=512, scope='self_attention')
        output = conv2d(input_=a3, output_dim=1, kernel_size=3, stride=1, name='d_h4_conv')
        dis_out = tf.sigmoid(output)  # 
        return dis_out



