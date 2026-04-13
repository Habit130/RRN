import tensorflow as _tf
import tf_slim as slim

tf = _tf.compat.v1
tf.disable_v2_behavior()


def xavier_initializer_conv2d():
    return tf.keras.initializers.glorot_uniform()


def layer_norm(x, scope):
    return slim.layer_norm(x, scope=scope)
