import tensorflow as tf
from tensorflow.keras.layers import Layer, Dense, LayerNormalization, Activation

tf.keras.backend.set_floatx('float32')
dtype = tf.keras.backend.floatx()


class MeanTensor(tf.keras.metrics.Metric):
    def __init__(self, name="mean_tensor", dtype=tf.float32):
        super().__init__(name=name, dtype=dtype)
        self.built_flag = False

    def build(self, input_shape):
        # If input is e.g. (batch, D1, D2...) we drop batch; if it's (D,) keep as-is.
        if len(input_shape) >= 2:
            tracked_shape = tuple(input_shape[1:])  # drop batch axis
        else:
            tracked_shape = tuple(input_shape)  # keep vector or scalar

        self.total = self.add_weight(
            name="total",
            shape=tracked_shape,
            initializer="zeros",
            dtype=self.dtype,
        )
        self.count = self.add_weight(
            name="count",
            shape=(),
            initializer="zeros",
            dtype=self.dtype,
        )
        self.built_flag = True

    def update_state(self, values, sample_weight=None):
        values = tf.cast(values, self.dtype)
        if not self.built_flag:
            self.build(values.shape)

        # Determine if there's an explicit batch dimension to reduce over.
        if len(values.shape) >= 2:
            # e.g., [batch, ...]: sum over batch
            batch_sum = tf.reduce_sum(values, axis=0)
            batch_count = tf.cast(tf.shape(values)[0], self.dtype)
        else:
            # vector or scalar: treat as one "batch"
            batch_sum = values
            batch_count = tf.constant(1.0, dtype=self.dtype)

        self.total.assign_add(batch_sum)
        self.count.assign_add(batch_count)

    def result(self):
        res = self.total / (self.count + 1e-8)
        # If scalar, make it length-1 so indexing like [-1] keeps working
        if res.shape.rank == 0:
            return tf.reshape(res, [1])
        return res

    def reset_states(self):
        if self.built_flag:
            self.total.assign(tf.zeros_like(self.total))
            self.count.assign(0.0)


class ContrastiveGaussianNoiseLayer(tf.keras.layers.Layer):
    def __init__(self, mean=0.0, std=1.0, **kwargs):
        super(ContrastiveGaussianNoiseLayer, self).__init__(**kwargs)
        self.mean = mean
        self.std = std

    def call_fn(self, inputs, duplicates):
        output_shape = tf.shape(tf.stack([tf.zeros_like(inputs)
                                          for _ in range(duplicates)], axis=2))
        return tf.random.normal(shape=output_shape, dtype=dtype)

    def __call__(self, inputs, duplicates, training=None, mask=None, *args, **kwargs):
        contrastive_samples = self.call_fn(inputs, duplicates) * self.std + self.mean

        return contrastive_samples

    def reset_states(self):
        pass


class ContrastiveDiscreteUniformNoiseLayer(tf.keras.layers.Layer):
    def __init__(self, minval=0, maxval=1, **kwargs):
        super(ContrastiveDiscreteUniformNoiseLayer, self).__init__(**kwargs)
        self.minval = minval
        self.maxval = maxval

    def call_fn(self, inputs, duplicates):
        output_shape = tf.shape(tf.stack([tf.zeros_like(inputs)
                                          for _ in range(duplicates)], axis=2))
        return tf.cast(tf.random.uniform(shape=output_shape, dtype=tf.int32, minval=self.minval, maxval=self.maxval+1), dtype)

    def __call__(self, inputs, duplicates, training=None, mask=None, *args, **kwargs):
        contrastive_samples = self.call_fn(inputs, duplicates)

        return contrastive_samples

    def reset_states(self):
        pass


class ResnetIdentityBlock(Layer):
    def __init__(self, hidden_size=50, activation='elu', max_norm=2.0):
        super(ResnetIdentityBlock, self).__init__(name='')

        self.activation = Activation(activation)
        self.dense1 = Dense(hidden_size, activation=None, use_bias=True)
        self.bn1 = tf.keras.layers.LayerNormalization()

        self.dense2 = Dense(hidden_size, activation=None, use_bias=True)
        self.bn2 = tf.keras.layers.LayerNormalization()

        self.dense3 = Dense(hidden_size, activation=None, use_bias=True)
        self.bn3 = tf.keras.layers.LayerNormalization()

        self.dense4 = Dense(hidden_size, activation=None, use_bias=True)
        self.bn4 = tf.keras.layers.LayerNormalization()

    def call(self, input_tensor, training=False):
        x = self.dense1(input_tensor)
        x = self.bn1(x, training=training)
        x = self.activation(x)

        x = self.dense2(x)
        x = self.bn2(x, training=training)
        x = self.activation(x)

        x = self.dense3(x)
        x = self.bn3(x, training=training)
        x = self.activation(x)

        x = self.dense4(x)
        x = self.bn4(x, training=training)

        x += input_tensor
        return self.activation(x)


# class SplitEvenOdd(Layer):
#     def __init__(self, axis, name='SplitEvenOdd'):
#         super(SplitEvenOdd, self).__init__(name='SplitEvenOdd')
#         self.axis = axis
#
#     def call(self, inputs):
#         # N = tf.shape(inputs)[1]
#         # odd_indices = tf.tile(
#         #     tf.expand_dims(tf.expand_dims(tf.range(start=0, limit=N, delta=2, dtype=tf.int64), 0), -1),
#         #     [inputs.shape[0], 1, 1])
#         # even_indices = tf.tile(
#         #     tf.expand_dims(tf.expand_dims(tf.range(start=1, limit=N, delta=2, dtype=tf.int64), 0), -1),
#         #     [inputs.shape[0], 1, 1])
#         #
#         # y_odd = tf.gather_nd(inputs, odd_indices, batch_dims=1)
#         # y_even = tf.gather_nd(inputs, even_indices, batch_dims=1)
#         shape = tf.shape(inputs)
#         y_ = tf.reshape(inputs,
#                         tf.concat(([shape[0], shape[1] // 2, 2], shape[2:]), 0))
#         start = tf.zeros(len(shape)+1, tf.int32)
#         y_odd = tf.squeeze(tf.slice(y_,
#                                     start,
#                                     tf.concat(([shape[0], shape[1] // 2, 1], shape[2:]), 0)), axis=2)
#         start = tf.tensor_scatter_nd_update(start, [[2]], [1])
#         y_even = tf.squeeze(tf.slice(y_,
#                                      start,
#                                      tf.concat(([shape[0], shape[1] // 2, 1], shape[2:]), 0)), axis=2)
#         return y_odd, y_even

# class Interleave(Layer):
#     def __init__(self, name='interleave'):
#         super(Interleave, self).__init__(name='interleave')
#
#     def call(self, inputs):
#         # N = tf.shape(inputs)[1]
#         # lower_indices = tf.range(start=0, limit=N // 2)
#         # upper_indices = tf.range(start=N // 2, limit=N)
#         # indices = tf.stack([lower_indices, upper_indices], axis=1)
#         # indices = tf.reshape(indices, [-1, 1])
#         # indices = tf.tile(indices[tf.newaxis, :, :], [inputs.shape[0], 1, 1])
#         # y = tf.gather_nd(inputs, indices, batch_dims=1)
#         shape = tf.shape(inputs)
#
#         y_ = tf.reshape(inputs, tf.concat(([shape[0], 2, shape[1] // 2], shape[2:]), 0))
#         y = tf.reshape(tf.transpose(y_, [0, 2, 1, 3]), tf.shape(inputs))
#         return y
#
#
# class F2(Layer):
#     def __init__(self, name='F2'):
#         super(F2, self).__init__()
#
#     @staticmethod
#     def mod(x, y):
#         x, y = tf.equal(x, 1), tf.equal(y, 1)
#         z = tf.cast(tf.math.logical_xor(x, y), dtype)
#         return z
#
#     def call(self, u1hardprev, u2hardprev):
#         u1hardprev, u2hardprev = tf.cast(u1hardprev, dtype), tf.cast(u2hardprev, dtype)
#         return tf.concat([F2.mod(u1hardprev, u2hardprev), u2hardprev], axis=1)
#
#

class SplitEvenOdd(Layer):
    def __init__(self, axis, name='SplitEvenOdd'):
        super(SplitEvenOdd, self).__init__(name=name)
        self.axis = axis

    def call(self, inputs):
        shape = tf.shape(inputs)
        y_ = tf.reshape(inputs,
                        tf.concat((shape[0:self.axis], [shape[self.axis] // 2, 2], shape[self.axis+1:]), 0))
        start = tf.zeros(len(shape)+1, tf.int32)
        y_odd = tf.squeeze(tf.slice(y_,
                                    start,
                                    tf.concat((shape[0:self.axis], [shape[self.axis] // 2, 1], shape[self.axis+1:]), 0)
                                    ), axis=self.axis+1)
        start = tf.tensor_scatter_nd_update(start, [[self.axis+1]], [1])
        y_even = tf.squeeze(tf.slice(y_,
                                     start,
                                     tf.concat((shape[0:self.axis], [shape[self.axis] // 2, 1], shape[self.axis+1:]), 0)), axis=self.axis+1)
        return y_odd, y_even

class Interleave(Layer):
    def __init__(self, axis=1, name='interleave'):
        super(Interleave, self).__init__(name='interleave')
        self.axis = axis

    def call(self, inputs):
        # N = tf.shape(inputs)[1]
        # lower_indices = tf.range(start=0, limit=N // 2)
        # upper_indices = tf.range(start=N // 2, limit=N)
        # indices = tf.stack([lower_indices, upper_indices], axis=1)
        # indices = tf.reshape(indices, [-1, 1])
        # indices = tf.tile(indices[tf.newaxis, :, :], [inputs.shape[0], 1, 1])
        # y = tf.gather_nd(inputs, indices, batch_dims=1)
        shape = tf.shape(inputs)
        N = shape[self.axis]
        perm = tf.reshape(tf.transpose(tf.reshape(tf.range(N), [2, -1])), [-1])
        out = tf.gather(inputs, perm, axis=self.axis)
        # perm = tf.concat((shape[0:self.axis], [2, shape[self.axis] // 2], shape[self.axis + 1:]), 0)
        #
        # y_ = tf.reshape(inputs, perm)
        #
        # # Indices of elements you want to switch
        # i, j = self.axis, self.axis + 1
        #
        # # Create a tensor with switched elements
        # indices = tf.range(perm.shape[0])
        # updated_indices = tf.tensor_scatter_nd_update(indices, [[i], [j]], [j, i])
        # y = tf.reshape(tf.transpose(y_, updated_indices), tf.shape(inputs))
        return out

class F2(Layer):
    def __init__(self, axis=1, name='F2'):
        super(F2, self).__init__()
        self.axis = axis

    @staticmethod
    def mod_inv(x, y):
        x, y = tf.equal(x, 1), tf.equal(y, 1)
        z = tf.cast(tf.math.logical_xor(x, y), tf.float32)
        return z

    @staticmethod
    def mod(x, y):
        x, y = tf.equal(x, 1), tf.equal(y, 1)
        z = tf.cast(tf.math.logical_xor(x, y), tf.float32)
        return z

    def call(self, u1hardprev, u2hardprev):
        return tf.concat([F2.mod(u1hardprev, u2hardprev), u2hardprev], axis=self.axis)

class Fq(Layer):
    def __init__(self, alphabet, axis=1, name='F2'):
        super(Fq, self).__init__()
        self.axis = axis
        self.q = alphabet

    #@staticmethod
    def mod(self, x, y):
        z = tf.add(x, y)
        z_mod_q = tf.cast(tf.math.mod(z, self.q), tf.float32)
        return z_mod_q

    def mod_inv(self, x, y):
        z = tf.subtract(x, y)
        z_mod_q = tf.cast(tf.math.mod(z + self.q, self.q), tf.float32)
        return z_mod_q

    def call(self, u1hardprev, u2hardprev):
        return tf.concat([self.mod_inv(u1hardprev, u2hardprev), u2hardprev], axis=self.axis)
