import os
import numpy as np
import tensorflow as tf
import struct
from tensorflow.keras.layers import Layer
from tensorflow.keras.models import Model
from tensorflow.python.keras import initializers
#from datasets import load_dataset
from scipy.optimize import minimize

tf.keras.backend.set_floatx('float32')
dtype = tf.keras.backend.floatx()


class Source(Model):
    def __init__(self, *args, **kwargs):
        super(Source, self).__init__()
        self.save_name = f"channel"
        self.cardinality_x = self.cardinality_s = 2

    def get_config(self):
        pass

    def kernel(self, *args):
        return

    def call(self, inputs, training=None, *args, **kwargs):
        y = self.kernel(inputs)
        return y

    def llr(self, y):
        return y

    @staticmethod
    def mod(x, y):
        x, y = tf.equal(x, 1), tf.equal(y, 1)
        z = tf.cast(tf.math.logical_xor(x, y), tf.float64)
        return z

    @staticmethod
    def sample_noise(batch_size, p):
        p_t = p * tf.ones(shape=[batch_size, 1], dtype=p.dtype)
        p_bar_t = 1 - p_t
        logits = tf.math.log(tf.concat([p_bar_t, p_t], axis=-1))
        noise = tf.cast(tf.random.categorical(logits=logits, num_samples=1), dtype)
        return noise

    @staticmethod
    def sample_from_probs(prob):
        logits = tf.math.log(prob + 1e-10)
        samples = tf.random.categorical(logits, 1)
        return tf.cast(samples, tf.float32)


class SourceMemory(Source):
    def __init__(self, batch_size, dim=1, **kwargs):
        super(SourceMemory, self).__init__()
        self.state = self.add_weight(name="state", shape=(batch_size,  dim), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.cardinality_x = self.cardinality_s = 2

    def get_config(self):
        pass

    def __call__(self, inputs, training=None, **kwargs):
        x = tf.cast(inputs, dtype)
        y = self.kernel(x)
        return y

    # def input_llr(self, shape):
    #     raise NotImplementedError

    def reset_state(self):
        self.state.assign(tf.zeros_like(self.state))


class Bernoulli(Source):
    def __init__(self, Px=None, *args, **kwargs):
        super(Bernoulli, self).__init__()
        self.type = "discrete"
        self.q = 2
        self.entropy = 0
        if Px is None:
            self.input_distribution = tf.constant((0.5, 0.5), dtype=tf.float32)
        else:
            self.input_distribution = tf.constant(Px, dtype=tf.float32)

    def llr(self, shape):
        logits = tf.math.log(self.input_distribution[0] / self.input_distribution[1])
        return tf.broadcast_to(logits, shape=shape)


    def sample_block(self, N, batch):
        # X, Y = list(), list()
        X = list()
        ex = self.llr(shape=(batch, 1))
        Px_ = tf.nn.sigmoid(-ex)
        # Px_ = self.emb2prob(ex)
        Px = tf.concat([1-Px_, Px_], axis=-1)
        for _ in range(N):
            x = self.sample_from_probs(Px)
            # if train:
            #     y = self.channel_train.call(x)
            # else:
            #     y = self.channel.call(x)
            X.append(x)
            # X.append(x), Y.append(y)
        return tf.stack(X, axis=1)


class Gaussian(Source):
    def __init__(self, mu=0.0, sigma=1.0, q=8):
        super().__init__()
        self.type = "continuous"
        self.mu = float(mu)
        self.sigma = float(sigma)
        self.q = int(q)        # the discrete alphabet the polar graph will use
        self.entropy = 0       # keep as is; your logging expects a discrete value

    def llr(self, shape):
        # Neutral prior embedding for continuous sources: zeros of shape [..., q-1]
        return tf.zeros(shape=shape, dtype=tf.float32)

    def sample_block(self, N, batch):
        # Continuous Gaussian samples X: shape [batch, N, 1]
        X = tf.random.normal((batch, N, 1), mean=self.mu, stddev=self.sigma, dtype=tf.float32)
        return X


class Bernoulli_bsc(Source):
    def __init__(self, Px=None, *args, **kwargs):
        super(Bernoulli_bsc, self).__init__()
        self.q = 2
        self.entropy = 0
        self.input_distribution = tf.constant((0.5, 0.5), dtype=tf.float32)
        self.type = "discrete"
        self.d = Px[0]
        # if Px is None:
        #     self.input_distribution = tf.constant((0.5, 0.5), dtype=tf.float32)
        # else:
        #     self.input_distribution = tf.constant(Px, dtype=tf.float32)

    def llr_s(self, shape):
        logits = tf.math.log(self.input_distribution[0] / self.input_distribution[1])
        return tf.broadcast_to(logits, shape=shape)

    def llr(self, x):
        x = tf.cast(x, tf.keras.backend.floatx())  # typically float32
        d = tf.cast(self.d, x.dtype)
        two = tf.cast(2.0, x.dtype)
        one = tf.cast(1.0, x.dtype)
        return tf.math.log((1 - d) / d) * (two * x - one)

    def sample_block(self, N, batch):
        # X, Y = list(), list()
        X = list()
        ex = self.llr_s(shape=(batch, 1))
        Px_ = tf.nn.sigmoid(-ex)
        # Px_ = self.emb2prob(ex)
        Px = tf.concat([1-Px_, Px_], axis=-1)
        for _ in range(N):
            x = self.sample_from_probs(Px)
            # if train:
            #     y = self.channel_train.call(x)
            # else:
            #     y = self.channel.call(x)
            X.append(x)
            # X.append(x), Y.append(y)

        x_b = tf.stack(X, axis=1)
        y_b = self.kernel(x_b)
        return x_b, y_b

    def kernel(self, x):
        logits = tf.tile(tf.math.log([[1 - self.d, self.d]]), [tf.shape(x)[0], 1])
        noise = tf.random.categorical(logits, tf.shape(x)[1])
        if len(tf.shape(x)) == 2:
            y = Source.mod(x, noise)
        elif len(tf.shape(x)) == 3:
            y = Source.mod(x, noise[:, :, tf.newaxis])
        else:
            raise ValueError("invalid input dim")
        return y


class Bernoulli_bsc_WZ(Source):
    def __init__(self, Px=None, *args, **kwargs):
        super(Bernoulli_bsc_WZ, self).__init__()
        self.q = 3
        self.entropy = 0
        self.input_distribution = tf.constant((0.5, 0.5), dtype=tf.float32)
        self.type = "discrete"
        self.d = Px[0]
        self.side_info = 0.2
        # if Px is None:
        #     self.input_distribution = tf.constant((0.5, 0.5), dtype=tf.float32)
        # else:
        #     self.input_distribution = tf.constant(Px, dtype=tf.float32)

    def llr_s(self, shape):
        logits = tf.math.log(self.input_distribution[0] / self.input_distribution[1])
        return tf.broadcast_to(logits, shape=shape)

    def llr_x(self, x):
        x = tf.cast(x, tf.keras.backend.floatx())  # typically float32
        d = tf.cast(self.d, x.dtype)
        two = tf.cast(2.0, x.dtype)
        one = tf.cast(1.0, x.dtype)
        return tf.math.log((1 - d) / d) * (two * x - one)

    def llr_y(self, y):
        y = tf.cast(y, tf.keras.backend.floatx())  # ensure float32 (or your global float type)
        s = tf.cast(self.side_info*(1-self.d)+(1-self.side_info)*self.d, y.dtype)  # match dtype
        two = tf.cast(2.0, y.dtype)
        one = tf.cast(1.0, y.dtype)
        return tf.math.log((1 - s) / s) * (two * y - one)

    def sample_block(self, N, batch):
        # X, Y = list(), list()
        X = list()
        ex = self.llr_s(shape=(batch, 1))
        Px_ = tf.math.sigmoid(-ex)
        # Px_ = self.emb2prob(ex)
        Px = tf.concat([1-Px_, Px_], axis=-1)
        for _ in range(N):
            x = self.sample_from_probs(Px)
            # if train:
            #     y = self.channel_train.call(x)
            # else:
            #     y = self.channel.call(x)
            X.append(x)
            # X.append(x), Y.append(y)

        x_b = tf.stack(X, axis=1)
        x_hat = self.kernel(x_b, self.d)
        y_b = self.kernel(x_b, self.side_info)
        return x_b, x_hat, y_b

    def kernel(self, x, p):
        logits = tf.tile(tf.math.log([[1 - p, p]]), [tf.shape(x)[0], 1])
        noise = tf.random.categorical(logits, tf.shape(x)[1])
        if len(tf.shape(x)) == 2:
            y = Source.mod(x, noise)
        elif len(tf.shape(x)) == 3:
            y = Source.mod(x, noise[:, :, tf.newaxis])
        else:
            raise ValueError("invalid input dim")
        return y


class MarkovBernoulliBSC_WZ(Source):
    """
    Binary first-order Markov source:
        X_0 ~ Bern(pi1) (default pi1=0.5)
        X_t = X_{t-1} xor Z_t,  Z_t ~ Bern(p_flip)

    Side information:
        Y_t = X_t xor E_t,  E_t ~ Bern(side_info)

    Returns from sample_block:
        x_b: [B, N, 1] float32 in {0,1}
        x_hat_dummy: [B, N, 1] float32 (zeros)
        y_b: [B, N, 1] float32 in {0,1}
    """

    def __init__(self, p_flip=0.1, side_info=0.2, pi1=0.5, *args, **kwargs):
        super(MarkovBernoulliBSC_WZ, self).__init__()
        self.q = 3
        self.type = "discrete"
        self.entropy = 0
        self.save_name = "MarkovBernoulliBSC_WZ"

        self.p_flip = tf.constant(p_flip, dtype=tf.float32)       # Markov flip prob
        self.side_info = tf.constant(side_info, dtype=tf.float32) # BSC crossover
        self.pi1 = tf.constant(pi1, dtype=tf.float32)             # P(X0=1)

        # Optional: a "prior" LLR for X0 if you ever want it
        self.input_distribution = tf.constant([1.0 - pi1, pi1], dtype=tf.float32)

    def llr_s(self, shape):
        logits = tf.math.log(self.input_distribution[0] / self.input_distribution[1])
        return tf.broadcast_to(logits, shape=shape)

    @staticmethod
    def _bsc_kernel_bits(x_int, p):
        """
        x_int: int32 tensor of shape [B, N] or [B, N, 1] with values {0,1}
        returns y_int same shape as x_int with y = x xor noise, noise~Bern(p)

        FIX: tf.random.categorical returns int64, so we cast noise -> int32
        before x0 + noise.
        """
        x_int = tf.cast(x_int, tf.int32)

        squeeze_last = (x_int.shape.rank == 3)
        if squeeze_last:
            x0 = tf.squeeze(x_int, axis=-1)  # [B,N] int32
        else:
            x0 = x_int                        # [B,N] int32

        B = tf.shape(x0)[0]
        N = tf.shape(x0)[1]

        # logits for Bern(p) over {0,1}
        logits_01 = tf.math.log(tf.stack([1.0 - p, p])[tf.newaxis, :])  # [1,2]
        logits_tiled = tf.tile(logits_01, [B * N, 1])                   # [B*N,2]

        noise = tf.random.categorical(logits_tiled, num_samples=1)      # [B*N,1] int64
        noise = tf.squeeze(noise, axis=1)                               # [B*N] int64
        noise = tf.cast(noise, tf.int32)                                # [B*N] int32
        noise = tf.reshape(noise, [B, N])                               # [B,N] int32

        y0 = tf.math.floormod(x0 + noise, 2)                            # int32

        if squeeze_last:
            y0 = y0[:, :, tf.newaxis]
        return y0

    @tf.function
    def sample_block(self, N, batch):
        """
        Generate X via Markov recursion, then Y via BSC.
        """
        N = tf.cast(N, tf.int32)
        batch = tf.cast(batch, tf.int32)

        # --- sample initial X0 ~ Bern(pi1) for each batch element
        logits0 = tf.math.log(tf.stack([1.0 - self.pi1, self.pi1])[tf.newaxis, :])  # [1,2]
        logits0 = tf.tile(logits0, [batch, 1])                                       # [B,2]
        x0 = tf.random.categorical(logits0, num_samples=1)                           # [B,1] int64
        x_prev = tf.squeeze(tf.cast(x0, tf.int32), axis=1)                           # [B] int32

        # --- Markov flips Z_t ~ Bern(p_flip), and X_t = X_{t-1} xor Z_t
        X = tf.TensorArray(dtype=tf.int32, size=N)
        X = X.write(0, x_prev)

        logitsZ = tf.math.log(tf.stack([1.0 - self.p_flip, self.p_flip])[tf.newaxis, :])  # [1,2]

        def cond(t, x_prev, X):
            return t < N

        def body(t, x_prev, X):
            logits = tf.tile(logitsZ, [batch, 1])               # [B,2]
            zt = tf.random.categorical(logits, 1)               # [B,1] int64
            zt = tf.squeeze(tf.cast(zt, tf.int32), axis=1)      # [B] int32
            xt = tf.math.floormod(x_prev + zt, 2)               # [B] int32 (xor)
            X = X.write(t, xt)
            return t + 1, xt, X

        t0 = tf.constant(1, tf.int32)
        _, _, X = tf.while_loop(cond, body, loop_vars=[t0, x_prev, X])

        x_seq = tf.transpose(X.stack(), perm=[1, 0])            # [B,N] int32

        # --- side information channel Y = X xor E, E~Bern(side_info)
        y_seq = self._bsc_kernel_bits(x_seq, self.side_info)    # [B,N] int32

        # cast to float and add last dim
        x_b = tf.cast(x_seq, tf.float32)[:, :, tf.newaxis]      # [B,N,1]
        y_b = tf.cast(y_seq, tf.float32)[:, :, tf.newaxis]      # [B,N,1]

        # keep your pipeline signature: (x, _, y)
        x_hat_dummy = tf.zeros_like(x_b)
        return x_b, x_hat_dummy, y_b


class CorrelatedSource_memoryless(Source):
    def __init__(self, Pxy=None, *args, **kwargs):
        super(CorrelatedSource, self).__init__()
    # def __init__(self, Pxy=None, *args, **kwargs):
        # Default: symmetric correlation (uniform marginals, 80% agreement)
        if Pxy is None:
            self.joint_distribution = tf.constant([[0.1, 0.2],
                                                   [0.1, 0.6]], dtype=tf.float32)
        else:
            self.joint_distribution = tf.constant(Pxy, dtype=tf.float32)  # shape [2, 2]

        # Sanity check: normalize if necessary
        total = tf.reduce_sum(self.joint_distribution)
        self.joint_distribution = self.joint_distribution / total
        self.entropy = 0
        self.q = 2
        # Compute marginals
        self.Px = tf.reduce_sum(self.joint_distribution, axis=1)  # shape [2]
        self.Py = tf.reduce_sum(self.joint_distribution, axis=0)  # shape [2]
        self.conditional_Px_given_y = self.joint_distribution / self.Py  # shape [2,2]

    # def sample_from_probs(self, probs):
    #     """Samples from categorical probs of shape [batch, 2]"""
    #     dist = tf.compat.v1.distributions.Categorical(probs=probs)
    #     return dist.sample()

    def sample_block(self, N, batch):
        """
        Returns:
            X: shape [batch, N]
            Y: shape [batch, N]
        """
        X = []
        Y = []

        # Step 1: sample Y^N
        y_probs = tf.broadcast_to(self.Py, shape=(batch, 2))
        for _ in range(N):
            y = self.sample_from_probs(y_probs)  # shape [batch]
            Y.append(y)
            y = tf.cast(tf.squeeze(y), dtype=tf.int32)
            # Step 2: sample X ~ P(X|Y)
            # Conditional probs: P(x|y) for each y in batch
            # For each y in batch, choose conditional dist from [2 x 2] table
            # indices = tf.stack([tf.range(batch), y], axis=1)  # shape [batch, 2]
            # px_given_y = tf.gather_nd(tf.transpose(self.conditional_Px_given_y), indices)  # shape [batch]
            # probs = tf.stack([1. - px_given_y, px_given_y], axis=1)  # shape [batch, 2]
            #
            cond_probs = tf.transpose(self.conditional_Px_given_y)  # shape [2, 2]
            probs = tf.gather(cond_probs, y)  # now shape is [batch, 2]
            x = self.sample_from_probs(probs)
            X.append(x)

        X = tf.stack(X, axis=1)  # shape [batch, N, 1]
        Y = tf.stack(Y, axis=1)  # shape [batch, N, 1]
        return X, Y

    def llr(self, shape):
        # Used only for memoryless source without side info (optional here)
        logits = tf.math.log(self.Px[0] / self.Px[1])
        return tf.broadcast_to(logits, shape=shape)


class CorrelatedSource(Source):
    def __init__(self, p=0.9, q=0.1, epsilon=0.1, *args, **kwargs):
        super(CorrelatedSource, self).__init__(*args, **kwargs)
        self.p = tf.constant(p, dtype=tf.float32)  # P(X_i=1 | X_{i-1}=1)
        self.q = tf.constant(q, dtype=tf.float32)  # P(X_i=1 | X_{i-1}=0)
        self.epsilon = tf.constant(epsilon, dtype=tf.float32)  # BSC flip prob
        self.entropy = 0
        self.type = "discrete"
        self.q = 2

    def sample_block(self, N, batch):
        """
        Returns:
            X: shape [batch, N, 1]
            Y: shape [batch, N, 1]
        """
        X = []
        Y = []

        # Step 1: sample X_0 ~ Ber(0.5)
        x0 = tf.random.uniform(shape=(batch, 1), minval=0, maxval=2, dtype=tf.int32)
        x0 = tf.cast(x0, tf.float32)  # 🔧 Fix: cast to float32 to match rest

        X.append(x0)

        x_prev = tf.cast(x0, tf.float32)

        for _ in range(1, N):
            # P(X_i = 1 | X_{i-1})
            p1 = x_prev * self.p + (1.0 - x_prev) * self.q  # shape [batch, 1]
            probs = tf.concat([1 - p1, p1], axis=-1)  # shape [batch, 2]
            x_i = self.sample_from_probs(probs)  # shape [batch, 1]
            x_prev = x_i
            X.append(x_i)

        X = tf.concat(X, axis=1)  # shape [batch, N]
        X_f = tf.cast(X, tf.float32)

        # Step 2: Generate Y = X ⊕ noise, where noise ~ Ber(ε)
        noise_probs = tf.broadcast_to([[1. - self.epsilon, self.epsilon]], [batch * N, 2])
        flip = self.sample_from_probs(noise_probs)  # shape [batch * N, 1]
        flip = tf.reshape(flip, shape=(batch, N))

        Y_f = tf.math.floormod(X_f + flip, 2)
        X = tf.cast(tf.expand_dims(X, axis=-1), tf.int32)  # [batch, N, 1]
        Y = tf.cast(tf.expand_dims(Y_f, axis=-1), tf.int32)

        return X, Y

    def llr(self, shape):
        # Optional: LLR using stationary dist of the Markov source
        a0 = self.q / (self.p + self.q)
        a1 = self.p / (self.p + self.q)
        logits = tf.math.log(a0 / a1)
        return tf.broadcast_to(logits, shape=shape)


class RandQ(Source):
    def __init__(self, alphabet, *args, **kwargs):
        super(RandQ, self).__init__()
        """
        Initializes a memoryless source with a given alphabet size q.
        The input distribution is generated randomly and normalized.
        """
        self.q = alphabet
        # Generate random probabilities and normalize them
        # self.input_distribution = tf.constant([0.15, 0.15, 0.05, 0.05, 0.6])#random_probs / np.sum(random_probs), dtype=tf.float32)
        # random_probs = np.random.rand(alphabet).astype(np.float32)
        # self.input_distribution = tf.constant(random_probs / np.sum(random_probs), dtype=tf.float32)

        alpha_values = np.ones(alphabet) * 0.1
        random_probs = np.random.dirichlet(alpha_values).astype(np.float32)
        #self.input_distribution = tf.constant(random_probs, dtype=tf.float32)
       # self.input_distribution = generate_fixed_entropy_distribution(q=self.q-3)
        #zero = tf.zeros([3])
        #self.input_distribution = tf.concat([self.input_distribution, zero], axis=-1)
        # self.input_distribution = np.load('P_x_memoryless_57.npy')

        # values = [0.235, 0.011, 0.000, 0.010, 0.007, 0.000, 0.000, 0.000, 0.006, 0.011,
        #           0.000, 0.179, 0.000, 0.246, 0.002, 0.001, 0.000, 0.002, 0.000, 0.000,
        #           0.004, 0.005, 0.000, 0.005, 0.000, 0.006, 0.029, 0.002, 0.097, 0.000,
        #           0.000, 0.017, 0.000, 0.000, 0.002, 0.001, 0.000, 0.000, 0.006, 0.000,
        #           0.000, 0.001, 0.000, 0.069, 0.000, 0.000, 0.000, 0.020, 0.000, 0.014,
        #           0.000, 0.009, 0.000, 0.001, 0.001, 0.000, 0.000]
        #
        # # Normalize to ensure it sums to 1
        # normalized_values = [v / sum(values) for v in values]
        #
        # self.input_distribution = tf.constant(normalized_values)

        self.input_distribution = tf.constant([
            0.65261044, 0.12048193, 0.06024096, 0.04016064, 0.03012048,
            0.02008032, 0.01506024, 0.01204819, 0.01004016, 0.00803213,
            0.00602410, 0.00502008, 0.00401606, 0.00301205, 0.00251004,
            0.00200803, 0.00180723, 0.00160643, 0.00140562, 0.00120482,
            0.00100402, 0.00080321, 0.00070281
        ], dtype=tf.float32)
        self.input_distribution = self.input_distribution / tf.reduce_sum(self.input_distribution)
        # Compute Shannon entropy in bits
        #self.input_distribution = tf.constant(random_probs / np.sum(random_probs), dtype=tf.float32)
        # self.input_distribution = tf.constant([0.15, 0.15, 0.05, 0.05, 0.6])  # random_probs / np.sum(random_probs), dtype=tf.float32)
        #self.input_distribution = np.load('P_x_memoryless3.1.npy')
        print(self.input_distribution)
        # print(entropy(self.input_distribution).numpy())
        self.entropy = entropy(self.input_distribution)
        print(self.entropy)

    def llr(self, shape):
        """
        Computes the LLR vector [P(x=1)/P(x=0), ..., P(x=q-1)/P(x=0)] and broadcasts it.
        Args:
            shape: The desired output shape.
        Returns:
            A tensor of shape `shape` containing the LLR vector broadcasted.
        """
        # Avoid divide by zero by adding a small epsilon
        epsilon = 1e-10
        p0 = self.input_distribution[0] + epsilon
        llr_vector = tf.math.log(self.input_distribution[1:] / p0)  # Compute LLR vector
        # llr_vector = tf.concat([tf.zeros([1], dtype=llr_vector.dtype), llr_vector], axis=0)
        return tf.broadcast_to(llr_vector, shape=shape)

    def sample_from_probs(self, probs):
        """
        Samples from a categorical distribution with given probabilities.
        Args:
            probs: A tensor of probabilities of shape [batch, q].
        Returns:
            A tensor of sampled indices of shape [batch, 1].
        """
        # return tf.random.categorical(probs, 1)
        return tf.random.categorical(tf.math.log(probs), 1)

    def sample_block(self, N, batch):
        """
        Generates a block of samples for the memoryless source.
        Args:
            N: Number of samples in each block.
            batch: Batch size.
        Returns:
            A tensor of shape [batch, N] with samples from the source.
        """
        # Expand input distribution to match the batch size
        probs = tf.broadcast_to(self.input_distribution, shape=(batch, self.q))

        # Generate N samples for each batch
        samples = [self.sample_from_probs(probs) for _ in range(N)]

        # Stack the samples to form the output block
        return tf.expand_dims(tf.cast(tf.concat(samples, axis=1), dtype=tf.float32),axis=2)


class Markov_2_old(SourceMemory):
    """
    """
    def __init__(self, batch_size, dim=1, p=0.1):
        super(Markov_2_old, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.cardinality_s = 2
        self.type = "discrete"
        self.q = 2
        self.state = self.add_weight(name="state", shape=(batch_size,  dim), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"
        self.entropy = 0
        def f_s(x, s, s_prime):
            if x == s_prime:
                p_s_prime = 1.0
            else:
                p_s_prime = 0.0
            return p_s_prime

        def f_x(x, s):
            if x == 0 and s == 0:
                p_x = 0.3
            elif x == 1 and s == 0:
                p_x = 0.7
            elif x == 0 and s == 1:
                p_x = 0.8
            elif x == 1 and s == 1:
                p_x = 0.2
            return p_x

        self.cardinality = cardinality = 2

        P_x = np.array([[f_x(x, s) for s in range(cardinality)]
                          for x in range(cardinality)])

        P_state = np.array([[[f_s(x, s, s_prime) for s_prime in range(cardinality)]
                             for s in range(cardinality)]
                            for x in range(cardinality)])

        self.joint = (P_x[:, :,  tf.newaxis] * P_state)
        self.P_x = tf.constant(P_x, dtype=dtype)
        self.P_state = tf.constant(P_state, dtype=dtype)
        print(self.P_x)
        alphabet = tf.constant([0, 1])
        X, S, S_ = tf.meshgrid(alphabet, alphabet, alphabet, indexing='ij')
        self.combinations = tf.cast(tf.stack([X, S, S_], axis=-1), dtype=tf.int32)

    def llr(self, shape):  # NOTE THAT THIS IS NOT AN LLR. This is in fact log of the joint probability
        if len(shape) == 3:
            tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
                          [shape[0], shape[1], 1, 1, 1, 1])
        elif len(shape) == 2:
            tmp = tf.tile(tf.expand_dims(self.combinations, 0),
                          [shape[0], 1, 1, 1, 1])
        # tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
        #               [tf.shape(x)[0], tf.shape(x)[1], 1, 1, 1, 1])

        prob = tf.gather_nd(self.joint, tmp)
        return tf.cast(tf.math.log(prob+ 1e-10), dtype)

    @tf.function
    def sample_block(self, N, batch):
        # State is previous symbol (0/1). Start at 0 for all batch elements.
        s = tf.zeros([batch], dtype=tf.int32)

        # Make a table p(x | s) with shape (s, x) = (2, 2)
        # Your P_x is shaped (x, s). Transpose once.
        p_x_given_s = tf.transpose(self.P_x)  # (2,2), rows: s, cols: x

        # Precompute logits once (categorical wants logits)
        logits_x_given_s = tf.math.log(p_x_given_s + 1e-10)  # (2,2)

        X = tf.TensorArray(dtype=tf.int32, size=N)

        i0 = tf.constant(0, dtype=tf.int32)

        def cond(i, s, X):
            return i < N

        def body(i, s, X):
            # Pick logits row per batch element: (batch, 2)
            logits = tf.gather(logits_x_given_s, s)

            # Sample x_t in {0,1}: categorical expects (batch, num_classes)
            xt = tf.random.categorical(logits, num_samples=1)  # (batch, 1)
            xt = tf.squeeze(xt, axis=1)  # (batch,)
            xt = tf.cast(xt, tf.int32)

            X = X.write(i, xt)

            # Deterministic state update: s_{t+1} = x_t
            s = xt
            return i + 1, s, X

        _, _, X = tf.while_loop(cond, body, loop_vars=[i0, s, X])

        # X.stack(): (N, batch) because each write is (batch,)
        X = X.stack()
        X = tf.transpose(X, perm=[1, 0])  # (batch, N)

        # If you really need float output:
        X = tf.cast(X, tf.float32)

        # If you need (batch, N, 1):
        X = tf.expand_dims(X, axis=-1)

        return X

    # @tf.function
    # def sample_block_works(self, N, batch):
    #     # Initialize the state vector with zeros for each sample in the batch
    #     s = tf.zeros(batch, dtype=tf.int32)
    #     X = tf.TensorArray(dtype=tf.float32, size=N)  # Use float32 since the sampled data might be float
    #
    #     P_x = self.P_x
    #     P_state = self.P_state
    #
    #     def loop_cond(i, s, X):
    #         return i < N
    #
    #     def loop_body(i, s, X):
    #         # Gather the probabilities for the current state vector across the batch
    #         e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
    #         e = tf.transpose(e)  # Shape: (batch, 2)
    #         xt = self.sample_from_probs(e)  # Shape: (batch,)
    #
    #         # Ensure xt is of the correct dtype
    #         xt = tf.cast(xt, tf.float32)  # Convert xt to float32
    #
    #         # Add xt to TensorArray X
    #         X = X.write(i, xt)
    #
    #         # Ensure xt and s have the same shape and stack them for indexing
    #         xt = tf.reshape(xt, (batch,))  # Reshape xt to (batch,)
    #         indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)  # Shape: (batch, 2)
    #
    #         # Update the state vector using the sampled value xt
    #         e = tf.gather_nd(P_state, indices)  # Shape: (batch, 2)
    #         s = self.sample_from_probs(e)  # Shape: (batch,)
    #         s = tf.cast(s, tf.int32)
    #         s = tf.reshape(s, (batch,))
    #         return i + 1, s, X
    #
    #     i = tf.constant(0)
    #     _, s, X = tf.while_loop(loop_cond, loop_body, [i, s, X])
    #
    #     X = X.stack()  # Shape: (N, batch)
    #
    #     X = tf.transpose(X, perm=[1, 0, 2])  # Shape: (batch, N)
    #
    #     # # Ensure that X has three dimensions (batch, N, 1)
    #     # X = tf.expand_dims(X, axis=-1)
    #
    #     return X
    # def sample_block(self, N, batch):
    #     # Initialize the state vector with zeros for each sample in the batch
    #     s = tf.zeros(batch, dtype=tf.int32)
    #     X = list()
    #
    #     P_x = self.P_x
    #     P_state = self.P_state
    #
    #     for _ in tf.range(N):
    #         # Gather the probabilities for the current state vector across the batch
    #         e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
    #         e = tf.transpose(e)  # Shape: (batch, 2)
    #         xt = self.sample_from_probs(e)  # Shape: (batch,)
    #         X.append(xt)
    #         # Ensure xt and s have the same shape and stack them for indexing
    #         xt = tf.reshape(xt, (batch,)) #tf.reshape(xt, [-1])  # Reshape xt to (batch,)
    #         indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)  # Shape: (batch, 2)
    #         # Update the state vector using the sampled value xt
    #         e = tf.gather_nd(P_state, indices)  # Shape: (batch, 2)
    #         s = self.sample_from_probs(e)  # Shape: (batch,)
    #         s = tf.cast(s, tf.int32)
    #         s = tf.reshape(s, (batch,))
    #         # Store the sampled value for this iteration
    #
    #     return tf.stack(X, axis=1)  # Shape: (batch, N)


class Markov_2alphabet(SourceMemory):
    """
    """
    def __init__(self, alphabet_x, batch_size, dim=1, p=0.1):
        super(Markov_2alphabet, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.cardinality_s = cardinality_s = alphabet_x
        self.q = alphabet_x
        self.type = "discrete"
        self.state = self.add_weight(name="state", shape=(batch_size,  dim), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"
        def f_s(x, s, s_prime):
            if x == s_prime:
                p_s_prime = 1.0
            else:
                p_s_prime = 0.0
            return p_s_prime
            # elif x == 2 and s_prime == 0:
            #     p_s_prime = 1.0

        def f_x(x, s):
            if x == 0 and s == 0:
                p_x = 0.75
            elif x == 1 and s == 0:
                p_x = 0.25
            elif x == 0 and s == 1:
                p_x = 0.25
            elif x == 1 and s == 1:
                p_x = 0.75
            return p_x



        P_x = np.array([[f_x(x, s) for s in range(cardinality_s)]
                          for x in range(self.q)])

        P_state = np.array([[[f_s(x, s, s_prime) for s_prime in range(cardinality_s)]
                             for s in range(cardinality_s)]
                            for x in range(self.q)])

        self.joint = (P_x[:, :,  tf.newaxis] * P_state)
        self.P_x = P_x
        self.P_state = P_state
        print(self.joint)
        alphabet_x = tf.constant(list(range(self.q)), dtype=tf.int32)
        alphabet_s = tf.constant(list(range(self.cardinality_s)), dtype=tf.int32)
        X, S, S_ = tf.meshgrid(alphabet_x, alphabet_s, alphabet_s, indexing='ij')
        self.combinations = tf.cast(tf.stack([X, S, S_], axis=-1), dtype=tf.int32)

    def llr(self, shape):  # NOTE THAT THIS IS NOT AN LLR. This is in fact log of the joint probability
        if len(shape) == 3:
            tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
                          [shape[0], shape[1], 1, 1, 1, 1])
        elif len(shape) == 2:
            tmp = tf.tile(tf.expand_dims(self.combinations, 0),
                          [shape[0], 1, 1, 1, 1])
        # tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
        #               [tf.shape(x)[0], tf.shape(x)[1], 1, 1, 1, 1])

        prob = tf.gather_nd(self.joint, tmp)
        return tf.cast(tf.math.log(prob+ 1e-10), dtype)

    def sample_block(self, N, batch):
        # Initialize the state vector with zeros for each sample in the batch
        # s = tf.zeros(batch, dtype=tf.int32)
        s = tf.random.uniform(shape=[batch], minval=0, maxval=self.q, dtype=tf.int32)

        X = tf.TensorArray(dtype=tf.float32, size=N)  # Use float32 since the sampled data might be float

        P_x = self.P_x
        P_state = self.P_state

        def loop_cond(i, s, X):
            return i < N

        def loop_body(i, s, X):
            # Gather the probabilities for the current state vector across the batch
            e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
            e = tf.transpose(e)  # Shape: (batch, 2)
            xt = self.sample_from_probs(e)  # Shape: (batch,)

            # Ensure xt is of the correct dtype
            xt = tf.cast(xt, tf.float32)  # Convert xt to float32

            # Add xt to TensorArray X
            X = X.write(i, xt)

            # Ensure xt and s have the same shape and stack them for indexing
            xt = tf.reshape(xt, (batch,))  # Reshape xt to (batch,)
            indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)  # Shape: (batch, 2)

            # Update the state vector using the sampled value xt
            e = tf.gather_nd(P_state, indices)  # Shape: (batch, 2)
            s = self.sample_from_probs(e)  # Shape: (batch,)
            s = tf.cast(s, tf.int32)
            s = tf.reshape(s, (batch,))
            return i + 1, s, X

        i = tf.constant(0)
        _, s, X = tf.while_loop(loop_cond, loop_body, [i, s, X])

        X = X.stack()  # Shape: (N, batch)

        X = tf.transpose(X, perm=[1, 0, 2])  # Shape: (batch, N)

        # # Ensure that X has three dimensions (batch, N, 1)
        # X = tf.expand_dims(X, axis=-1)

        return X
    # def sample_block(self, N, batch):
    #     # Initialize the state vector with zeros for each sample in the batch
    #     s = tf.zeros(batch, dtype=tf.int32)
    #     X = list()
    #
    #     P_x = self.P_x
    #     P_state = self.P_state
    #
    #     for _ in tf.range(N):
    #         # Gather the probabilities for the current state vector across the batch
    #         e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
    #         e = tf.transpose(e)  # Shape: (batch, 2)
    #         xt = self.sample_from_probs(e)  # Shape: (batch,)
    #         X.append(xt)
    #         # Ensure xt and s have the same shape and stack them for indexing
    #         xt = tf.reshape(xt, (batch,)) #tf.reshape(xt, [-1])  # Reshape xt to (batch,)
    #         indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)  # Shape: (batch, 2)
    #         # Update the state vector using the sampled value xt
    #         e = tf.gather_nd(P_state, indices)  # Shape: (batch, 2)
    #         s = self.sample_from_probs(e)  # Shape: (batch,)
    #         s = tf.cast(s, tf.int32)
    #         s = tf.reshape(s, (batch,))
    #         # Store the sampled value for this iteration
    #
    #     return tf.stack(X, axis=1)  # Shape: (batch, N)


class Markov_qalphabet(SourceMemory):
    def __init__(self, alphabet_x, batch_size, dim=1, p=0.1):
        super(Markov_qalphabet, self).__init__(batch_size, dim, name='ising')
        self.cardinality_s = alphabet_x
        self.q = alphabet_x
        self.entropy = 0
        self.type = "discrete"
        # Initialize state
        self.state = self.add_weight(name="state", shape=(batch_size, dim), dtype=tf.float32, trainable=False,
                                     initializer=tf.keras.initializers.Constant(0.0))
        self.save_name = f"Markov"

        # Randomly initialize P_x such that probabilities sum to 1 per state
        self.P_x = np.random.dirichlet(np.random.exponential(scale=0.2, size=self.q), size=self.q)  # Shape (q, q)
        self.P_x /= np.sum(self.P_x, axis=0, keepdims=True)  # Shape (q, q)
        #np.save('P_x.npy', self.P_x)
        self.P_x = np.load('P_x7.npy')
        # print(self.P_x)
        # self.P_x = np.array([[0.064, 0.400, 1.000], [0.307, 0.340, 0.000], [0.629, 0.260, 0.000]], dtype=np.float32)
        # Generate state transition probabilities ensuring a proper Markov chain
        self.P_state = np.zeros((self.q, self.q, self.q))
        # for x in range(self.q):
        #     for s in range(self.q):
        #         self.P_state[x, :,s] = np.random.dirichlet(np.ones(self.q))  # Shape (q, q, q)
        for x in range(self.q):
            self.P_state[x, :, x] = 1

        # Compute joint probabilities ensuring sum to 1 for each state s
        self.joint = np.zeros((self.q, self.q, self.q))
        for s in range(self.q):
            self.joint[:, s, :] = self.P_x[:, s, np.newaxis] * self.P_state[:, s, :]
            self.joint[:, s, :] /= np.sum(self.joint[:, s, :])  # Normalize to ensure sum=1
        print(self.joint)
        self.stationary_s = compute_stationary_state(self.joint)
        print(f"The entropy rate is:\n {entropy_rate_markov(self.P_x.T)}")
        # Create tensors for indexing
        alphabet_x = tf.constant(list(range(self.q)), dtype=tf.int32)
        alphabet_s = tf.constant(list(range(self.cardinality_s)), dtype=tf.int32)
        X, S, S_ = tf.meshgrid(alphabet_x, alphabet_s, alphabet_s, indexing='ij')
        self.combinations = tf.cast(tf.stack([X, S, S_], axis=-1), dtype=tf.int32)

    def sample_block(self, N, batch):
        stationary_s_tiled = tf.tile(tf.expand_dims(self.stationary_s, 0), [batch, 1])
        samples_batch = self.sample_from_probs(stationary_s_tiled)  # returns shape [batch, 1]
        s = tf.cast(tf.squeeze(samples_batch, axis=1), tf.int32)


        # s = tf.random.uniform(shape=[batch], minval=0, maxval=self.q, dtype=tf.int32)
        X = tf.TensorArray(dtype=tf.float32, size=N)

        def loop_cond(i, s, X):
            return i < N

        def loop_body(i, s, X):
            e = tf.gather(self.P_x, s, axis=1)  # Get transition probabilities
            e = tf.transpose(e)
            xt = self.sample_from_probs(e)
            xt = tf.cast(xt, tf.float32)
            X = X.write(i, xt)

            xt = tf.reshape(xt, (batch,))
            indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)
            e = tf.gather_nd(self.P_state, indices)
            s = self.sample_from_probs(e)
            s = tf.cast(s, tf.int32)
            s = tf.reshape(s, (batch,))

            return i + 1, s, X

        i = tf.constant(0)
        _, s, X = tf.while_loop(loop_cond, loop_body, [i, s, X])
        X = X.stack()
        X = tf.transpose(X, perm=[1, 0, 2])
        return X

    def llr(self, shape):  # NOTE THAT THIS IS NOT AN LLR. This is in fact log of the joint probability
        if len(shape) == 3:
            tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
                          [shape[0], shape[1], 1, 1, 1, 1])
        elif len(shape) == 2:
            tmp = tf.tile(tf.expand_dims(self.combinations, 0),
                          [shape[0], 1, 1, 1, 1])
        # tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
        #               [tf.shape(x)[0], tf.shape(x)[1], 1, 1, 1, 1])

        prob = tf.gather_nd(self.joint, tmp)
        return tf.cast(tf.math.log(prob+ 1e-10), dtype)


class Markov_work(SourceMemory):
    def __init__(self, batch_size, dim=1, p=0.1, order=1):
        super(Markov_work, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.q = 2
        self.type = "discrete"
        self.order = order
        self.cardinality = 2 ** order
        self.state = self.add_weight(name="state", shape=(batch_size, dim, order), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"

        # Generate emission probabilities
       # self.P_x = generate_strong_memory_emission(order=order, seed=42)
        self.P_x = generate_strong_memory_emission(order=order, high_prob=0.98, low_prob=0.02, seed=42)

        print("Emission Probability Matrix P(X|S):")
        print(self.P_x)

        # Generate transition matrix using your exact structure
    #    P_order = generate_transition_matrix(order, self.P_x[0, :])
        H = 0# entropy_rate_markov(P_order)
        self.entropy = H
        print("Entropy rate:")
        print(H)

    @tf.function
    def sample_block(self, N, batch):
        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)
        X = tf.TensorArray(dtype=tf.float32, size=N)

        P_x = self.P_x

        for i in range(N):
            e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
            e = tf.transpose(e)  # Shape: (batch, 2)

            logits = tf.math.log(e + 1e-10)  # Convert to logits
            xt = tf.random.categorical(logits, 1)[:, 0]  # Sample from the emission probabilities

            # Write the sample with expanded dimension
            X = X.write(i, tf.expand_dims(tf.cast(xt, tf.float32), axis=-1))

            # Efficient state transition calculation without large matrix
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        X = X.stack()  # Shape: (N, batch, 1)
        X = tf.transpose(X, perm=[1, 0, 2])  # Shape: (batch, N, 1)
        return X

    def llr(self, shape):
        P_x = self.P_x
        batch = shape[0]
        N = shape[1]
        llr_values = tf.TensorArray(dtype=tf.float32, size=N)

        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)

        for i in range(N):
            e = tf.gather(P_x, s, axis=1)
            e = tf.transpose(e)  # Shape: (batch, 2)

            logits = tf.math.log(e + 1e-10)
            xt = tf.random.categorical(logits, 1)[:, 0]  # Correct sampling

            llr_values = llr_values.write(i, tf.math.log(e[:, 1] / (e[:, 0] + 1e-10)))

            # Efficient state transition without large matrix
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        llr_values = llr_values.stack()
        llr_values = tf.transpose(llr_values, perm=[1, 0])

        return llr_values


class Markov(SourceMemory):
    def __init__(self, batch_size, dim=1, p=0.1, order=1):
        super(Markov, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.q = 2
        self.order = order
        self.type = "discrete"
        self.cardinality = 2 ** order
        self.state = self.add_weight(name="state", shape=(batch_size, dim, order), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"

        # Emission probabilities
        self.high_prob = tf.constant(0.98, dtype=tf.float32)
        self.low_prob = tf.constant(0.02, dtype=tf.float32)
        self.seed = 42

        # Precompute group mask: group_mask[s] = 0 if s in group_0 (favor 0), else 1
        group_mask = self._compute_group_mask(order, seed=self.seed)
        self.group_mask = tf.constant(group_mask, dtype=tf.int32)  # shape (2^order,)

        print("Emission probabilities generated with structure matching original.")
        self.entropy = 0  # placeholder
        print("Entropy rate:")
        print(self.entropy)

    def _compute_group_mask(self, order, seed):
        num_states = 2 ** order
        np.random.seed(seed)
        indices = np.arange(num_states)
        np.random.shuffle(indices)
        group_mask = np.zeros(num_states, dtype=np.int32)
        group_mask[indices[num_states // 2:]] = 1  # second half: favor 1
        return group_mask

    def _emission_probs_for_state(self, s):
        """
        Computes emission probabilities P(x|s) using precomputed group_mask.
        """
        group = tf.gather(self.group_mask, s)  # 0 if favor 0, 1 if favor 1

        p0 = tf.where(group == 0, self.high_prob, self.low_prob)
        p1 = 1.0 - p0
        return tf.stack([p0, p1], axis=1)  # shape (batch, 2)


    @tf.function
    def sample_block(self, N, batch):
        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)
        X = tf.TensorArray(dtype=tf.float32, size=N)

        for i in range(N):
            e = self._emission_probs_for_state(s)

            logits = tf.math.log(e + 1e-10)
            xt = tf.random.categorical(logits, 1)[:, 0]

            X = X.write(i, tf.expand_dims(tf.cast(xt, tf.float32), axis=-1))
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        X = X.stack()
        X = tf.transpose(X, perm=[1, 0, 2])
        return X

    def llr(self, shape):
        batch = shape[0]
        N = shape[1]
        llr_values = tf.TensorArray(dtype=tf.float32, size=N)

        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)

        for i in range(N):
            e = self._emission_probs_for_state(s)
            llr_t = tf.math.log(e[:, 1] / (e[:, 0] + 1e-10))
            llr_values = llr_values.write(i, llr_t)

            logits = tf.math.log(e + 1e-10)
            xt = tf.random.categorical(logits, 1)[:, 0]
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        llr_values = llr_values.stack()
        llr_values = tf.transpose(llr_values, perm=[1, 0])
        return llr_values


class Markov_3(SourceMemory):
    def __init__(self, batch_size, dim=1, p=0.1, order=1):
        super(Markov, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.q = 2
        self.order = order
        self.cardinality = 2 ** order
        self.state = self.add_weight(name="state", shape=(batch_size, dim, order), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"

        # Generate emission probabilities
        self.P_x = generate_strong_memory_emission(order=order, seed=42)

        print("Emission Probability Matrix P(X|S):")
        print(self.P_x)

        # Generate transition matrix using your exact structure
        # P_order = generate_transition_matrix(order, self.P_x[0, :])
        H = 0 #entropy_rate_markov(P_order)
        self.entropy = H
        print("Entropy rate:")
        print(H)

        self.P_state = self.generate_state_transition_matrix(order)
        self.joint = (self.P_x[:, :, tf.newaxis] * self.P_state)

    def generate_state_transition_matrix(self, order):
        cardinality = 2 ** order
        P_state = np.zeros((2, cardinality, cardinality))
        for x in range(2):
            for s in range(cardinality):
                next_s = ((s << 1) | x) & (cardinality - 1)
                P_state[x, s, next_s] = 1.0
        return P_state

    @tf.function
    def sample_block(self, N, batch):
        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)
        X = tf.TensorArray(dtype=tf.float32, size=N)

        P_x = self.P_x

        for i in range(N):
            e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
            e = tf.transpose(e)  # Shape: (batch, 2)

            logits = tf.math.log(e + 1e-10)  # Convert to logits
            xt = tf.random.categorical(logits, 1)[:, 0]  # Sample from the emission probabilities

            # Write the sample with expanded dimension
            X = X.write(i, tf.expand_dims(tf.cast(xt, tf.float32), axis=-1))

            # Update state using TensorFlow bitwise operations
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        X = X.stack()  # Shape: (N, batch, 1)
        X = tf.transpose(X, perm=[1, 0, 2])  # Shape: (batch, N, 1)
        return X

    def llr(self, shape):
        P_x = self.P_x
        batch = shape[0]
        N = shape[1]
        llr_values = tf.TensorArray(dtype=tf.float32, size=N)

        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)

        for i in range(N):
            e = tf.gather(P_x, s, axis=1)
            e = tf.transpose(e)  # Shape: (batch, 2)

            logits = tf.math.log(e + 1e-10)
            xt = tf.random.categorical(logits, 1)[:, 0]  # Correct sampling

            llr_values = llr_values.write(i, tf.math.log(e[:, 1] / (e[:, 0] + 1e-10)))

            # State transition using TensorFlow bitwise operations
            s = (tf.bitwise.left_shift(s, 1) | tf.cast(xt, tf.int32)) & (self.cardinality - 1)

        llr_values = llr_values.stack()
        llr_values = tf.transpose(llr_values, perm=[1, 0])

        return llr_values


class Markov_2(SourceMemory):
    """
    """
    def __init__(self, batch_size, dim=1, p=0.1, order=1):
        super(Markov_2, self).__init__(batch_size, dim, name='ising')
        self.p = tf.constant(p, dtype=dtype)
        self.q = 2
        self.order = order
        self.cardinality = 2 ** order
        self.type = "discrete"
        self.state = self.add_weight(name="state", shape=(batch_size, dim, order), dtype=dtype, trainable=False,
                                     initializer=initializers.constant(0.0))
        self.save_name = f"Markov"

        # Generate random emission probabilities for f_x
        # self.P_x = np.random.rand(2, self.cardinality)  # Random probabilities P(X|S)
        # self.P_x[1,:] = 3*self.P_x[1,:]
        # self.P_x /= self.P_x.sum(axis=0)  # Normalize to ensure they are valid probabilities
        #
        # self.P_x = tf.transpose(tf.constant([[0.865, 0.135], [0.104, 0.896], [0.482, 0.518], [0.702, 0.298]], dtype=tf.float64))

        #self.P_x = tf.constant([[0.266,0.172,0.291,0.422,0.032,0.287,0.242,0.693,0.440,0.333,0.216,0.206,0.211,0.665,0.400,0.207,0.156,0.192,0.399,0.122,0.219,0.190,0.296,0.027,0.265,0.458,0.566,0.341,0.227,0.764,0.111,0.038,0.001,0.015,0.283,0.111,0.773,0.001,0.043,0.528,0.012,0.072,0.045,0.823,0.341,0.083,0.492,0.066,0.218,0.620,0.339,0.894,0.273,0.083,0.166,0.113,0.354,0.725,0.035,0.173,0.961,0.169,0.006,0.235],[0.734,0.828,0.709,0.578,0.968,0.713,0.758,0.307,0.560,0.667,0.784,0.794,0.789,0.335,0.600,0.793,0.844,0.808,0.601,0.878,0.781,0.810,0.704,0.973,0.735,0.542,0.434,0.659,0.773,0.236,0.889,0.962,0.999,0.985,0.717,0.889,0.227,0.999,0.957,0.472,0.988,0.928,0.955,0.177,0.659,0.917,0.508,0.934,0.782,0.380,0.661,0.106,0.727,0.917,0.834,0.887,0.646,0.275,0.965,0.827,0.039,0.831,0.994,0.765]],dtype=tf.float64)

        #self.P_x = generate_strong_memory_emission(order=order, seed=42)
        self.P_x = tf.constant([[0.3, 0.8],
                                [0.7, 0.2]], dtype=dtype)
        print("Emission Probability Matrix P(X|S):")
        print(self.P_x)
        P_order = generate_transition_matrix(order, self.P_x[0, :])
        H = entropy_rate_markov(P_order)
        self.entropy = H
        print("Entropy rate:")
        print(H)
        def f_s(x, s, s_prime):
            """
            Transition function from state s to s_prime given observation x.
            For a k-order Markov chain, s and s_prime are represented as binary strings.
            """
            # The new state should match the shift of the previous state with the new bit x
            if s_prime[:-1] == s[1:] and int(s_prime[-1]) == x:
                return 1.0
            else:
                return 0.0
        self.cardinality_x = 2

        # Compute the state transition matrix P(S^+|S, X)
        P_state = np.array([[[f_s(x, f"{s:0{order}b}", f"{s_prime:0{order}b}")
                              for s_prime in range(self.cardinality)]
                             for s in range(self.cardinality)]
                            for x in range(self.cardinality_x)])

        self.P_state = P_state
        self.joint = (self.P_x[:, :, tf.newaxis] * P_state)

        alphabet_x = tf.constant([0, 1])
        alphabet_s = tf.constant(list(range(self.cardinality)), dtype=tf.int32)
        X, S, S_ = tf.meshgrid(alphabet_x, alphabet_s, alphabet_s, indexing='ij')
        self.combinations = tf.cast(tf.stack([X, S, S_], axis=-1), dtype=tf.int32)

    def llr(self, shape):
        if len(shape) == 3:
            tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
                          [shape[0], shape[1], 1, 1, 1, 1])
        elif len(shape) == 2:
            tmp = tf.tile(tf.expand_dims(self.combinations, 0),
                          [shape[0], 1, 1, 1, 1])
        # tmp = tf.tile(tf.expand_dims(tf.expand_dims(self.combinations, 0), 0),
        #               [tf.shape(x)[0], tf.shape(x)[1], 1, 1, 1, 1])

        prob = tf.gather_nd(self.joint, tmp)
        return tf.cast(tf.math.log(prob+ 1e-10), dtype)

    @tf.function
    def sample_block(self, N, batch):
        # Initialize the state vector with zeros for each sample in the batch
        # s = tf.zeros(batch, dtype=tf.int32)
        s = tf.random.uniform(shape=(batch,), minval=0, maxval=self.cardinality, dtype=tf.int32)
        X = tf.TensorArray(dtype=tf.float32, size=N)  # Use float32 since the sampled data might be float

        P_x = self.P_x
        P_state = self.P_state

        def loop_cond(i, s, X):
            return i < N

        def loop_body(i, s, X):
            # Gather the probabilities for the current state vector across the batch
            e = tf.gather(P_x, s, axis=1)  # Shape: (2, batch)
            e = tf.transpose(e)  # Shape: (batch, 2)
            xt = self.sample_from_probs(e)  # Shape: (batch,)

            # Ensure xt is of the correct dtype
            xt = tf.cast(xt, tf.float32)  # Convert xt to float32

            # Add xt to TensorArray X
            X = X.write(i, xt)

            # Ensure xt and s have the same shape and stack them for indexing
            xt = tf.reshape(xt, (batch,))  # Reshape xt to (batch,)
            indices = tf.stack([tf.cast(xt, tf.int32), s], axis=1)  # Shape: (batch, 2)

            # Update the state vector using the sampled value xt
            e = tf.gather_nd(P_state, indices)  # Shape: (batch, 2)
            s = self.sample_from_probs(e)  # Shape: (batch,)
            s = tf.cast(s, tf.int32)
            s = tf.reshape(s, (batch,))
            return i + 1, s, X

        i = tf.constant(0)
        _, s, X = tf.while_loop(loop_cond, loop_body, [i, s, X])

        X = X.stack()  # Shape: (N, batch)

        X = tf.transpose(X, perm=[1, 0, 2])  # Shape: (batch, N)

        # # Ensure that X has three dimensions (batch, N, 1)
        # X = tf.expand_dims(X, axis=-1)

        return X


class Corpus:
    def __init__(self, corpus_path, use_bits=True, *args, **kwargs):
        use_bits = False
        self.alphabet = 27
        self.download_dataset()
        self.file_name = self.get_file_name(corpus_path, *args, **kwargs)
        self.save_name = "corpus"
        self.binary_content_tf = self.convert_to_binary(use_bits=use_bits)
        self.tf_dataset = None
        self.tf_distributed_dataset = None
        self.index = tf.Variable(0, dtype=tf.int32, trainable=False)
        self.sample_block = self.sample_epoch_block

    @staticmethod
    def get_file_name(corpus_path, *args, **kwargs):
        return os.path.join(corpus_path, "name.txt")

    def llr(self, shape):
        raise NotImplementedError

    def download_dataset(self):
        return

    def convert_to_binary(self, is_binary=False, *args, **kwargs):
        content = self.read_file(self.file_name, is_binary=is_binary)
        binary_content = ''.join(format(ord(c), '08b') for c in content)
        return tf.constant([int(bit) for bit in binary_content], dtype=tf.int32)

    @staticmethod
    def read_file(filename, is_binary=False):
        """Read the file content."""
        mode = 'rb' if is_binary else 'r'
        with open(filename, mode) as file:
            return file.read()

    def sample_random_block(self, N, batch): # sample_random_block
        length = self.binary_content_tf.shape[0]
        max_start_index = length - N
        # Randomly select starting indices
        start_indices = tf.random.uniform(shape=(batch,), minval=0, maxval=max_start_index, dtype=tf.int32)
        # Gather sequences of length `n` starting from each index
        sampled_sequences_ = tf.map_fn(
            lambda idx: self.binary_content_tf[idx:idx + N],
            start_indices,
            fn_output_signature=tf.TensorSpec(shape=(N,), dtype=tf.int32))
        # Reshape to (b, n, 1)
        sampled_sequences = tf.reshape(sampled_sequences_, (batch, N, 1))
        return sampled_sequences

    def sample_epoch_block(self, N, batch):
        length = self.binary_content_tf.shape[0]

        if self.index < batch * N:
            # self.index.assign(0)
            tf.print("epoch_started with index", self.index)

        sampled_sequences = tf.reshape(self.binary_content_tf[self.index:self.index + batch * N], (batch, N, 1))
        self.index.assign(tf.math.floormod(self.index + batch * N, length - batch * N))
        return sampled_sequences

    def data_generator(self, N, batch):
        while True:
            yield self.sample_block(N, batch)

    def set_tf_dataset(self, N, batch):
        self.tf_dataset = tf.data.Dataset.from_generator(
            lambda: self.data_generator(N, batch),  # Generator function
            output_signature=tf.TensorSpec(shape=(batch, N, 1), dtype=tf.int32)  # Specify the output shape and type
        )

    def set_tf_distributed_dataset(self, distribute_strategy):
        self.tf_distributed_dataset = iter(distribute_strategy.experimental_distribute_dataset(self.tf_dataset))

    def sample_distributed(self):
        return next(self.tf_distributed_dataset)

    def polar_design(self, N, batch, polar):
        raise NotImplementedError
        @tf.function
        def run(x):
            ex_enc = polar.Ex(tf.zeros(shape=(batch, N, 1)))

            ce_x, norm = polar.nsc_loss(ex_enc, x)
            return ce_x / np.log(2.0), norm

        n = int(np.log2(N))

        length = self.binary_content_tf.shape[0] - (self.binary_content_tf.shape[0] % (N * batch))
        loss_metric = tf.keras.metrics.Mean(name="loss")
        norm_metric = tf.keras.metrics.Mean(name="norm")
        ce_design = np.zeros(shape=(n+1, N))
        for start in range(0, length, N * batch):
            x_long = self.binary_content_tf[start:start + N * batch]
            x_reshaped = tf.reshape(x_long, (batch, N, 1))
            ce, norm = run(x_reshaped)
            ce_design += np.sum(ce, axis=0)
            loss_metric.update_state(ce[:, -1, :])
            norm_metric.update_state(norm)
            if start % (N * batch * 100) == 0:
                print(f"iter: {start / length : 4.3f} "
                      f"loss: {loss_metric.result(): 4.3f} "
                      f"norm: {norm_metric.result(): 4.3f}")
        # ce_design /= length
        print(f"loss: {loss_metric.result(): 4.3f}")
        # print(np.sort(ce_design))
        des = ce_design / (length / N)
        for i in range(n + 1):
            noisy = np.mean(des[i] > 0.99) * 100
            clean = np.mean(des[i] < 0.01) * 100
            print(f"{i :4d} ce: {np.mean(des[i]) :4.3f} noisy: {noisy :4.1f}, clean: {clean:4.1f}, else: {100. - noisy - clean :4.1f}")
        print("")


class Canterbury(Corpus):
    def __init__(self, corpus_path, *args, **kwargs):
        super().__init__(corpus_path, *args, **kwargs)
        self.save_name = "canterbury_alice"

    @staticmethod
    def get_file_name(corpus_path, *args, **kwargs):
        return os.path.join(corpus_path, "alice29.txt")

    # Todo: In train we take a randomized block from the file, and in the inference we should take in order
    # Todo: Replace zlib (line 160) with polar code compressor
    # def compress_in_blocks(self, binary_file, output_file, block_size=1024):
    #     """Compress the binary file in blocks of 1024 bits."""
    #     with open(binary_file, 'rb') as bin_file, open(output_file, 'wb') as compressed_file:
    #         block = bin_file.read(block_size // 8)
    #         while block:
    #             compressed_block = zlib.compress(block)
    #             compressed_file.write(compressed_block)
    #             block = bin_file.read(block_size // 8)
    #
    #
    # # Todo: Add metrics to process_corpus (compression ratio, time, decompression time)
    # def process_corpus(self, output_dir):
    #     """Convert files from the Canterbury Corpus and compress them."""
    #     if not os.path.exists(output_dir):
    #         os.makedirs(output_dir)
    #
    #     for filename in os.listdir(self.corpus_path):
    #         file_path = os.path.join(self.corpus_path, filename)
    #         is_binary = not filename.endswith('.txt') and not filename.endswith('.html')
    #
    #         content = self.read_file(file_path, is_binary=is_binary)
    #
    #         binary_file = os.path.join(output_dir, f"{filename}.bin")
    #         compressed_file = os.path.join(output_dir, f"{filename}.compressed")
    #
    #         # Convert to binary and write to a file
    #         self.write_binary_file(content, binary_file, is_binary=is_binary)
    #
    #         # Compress the binary file in blocks
    #         self.compress_in_blocks(binary_file, compressed_file)
    #         print(f"Processed {filename}")


class PTB(Corpus):
    def __init__(self, corpus_path, split_type='train', *args, **kwargs):
        valid_splits = {"train", "valid", "test"}
        # Assert that the provided split_type is in the set of valid options
        assert split_type in valid_splits, f"Invalid split_type: {split_type}. Must be one of {valid_splits}."
        super(PTB, self).__init__(corpus_path, split_type=split_type, *args, **kwargs)
        self.alphabet = 49
        self.q = 49
        self.entropy = 0

        self.save_name = f"ptb_binary_char_{split_type}"
        print(f"source name: {self.save_name}, length: {self.binary_content_tf.shape[0]: ,d}")

    def convert_to_binary(self, is_binary=False, use_min_bits=False, use_bits=False):
        content = self.read_file(self.file_name, is_binary=is_binary)
        unique = np.unique(list(content))
        # print(len(content), len(unique), unique)
        content = content.replace('<unk>', chr(255))
        unique = np.sort(np.unique(list(content)))
        # print(len(content), len(unique), unique)
        if use_bits:
            self.alphabet = 2
            if not use_min_bits:
                print("8bits")
                binary_content = ''.join(format(ord(c), '08b') for c in content)
            else:
                print("6bits")
                encoded_mapping = {char: format(idx, '06b') for idx, char in enumerate(unique)}
                binary_content = ''.join(encoded_mapping[char] for char in content)

            print(f"{len(binary_content): ,d}")
            tf_data = tf.constant([int(bit) for bit in binary_content], dtype=tf.int32)
        else:
            print("char indices")
            self.alphabet = 49
            encoded_mapping = {char: idx for idx, char in enumerate(unique)}
            char_content = [encoded_mapping[char] for char in content]
            tf_data = tf.constant(char_content, dtype=tf.int32)
            print(f"{len(char_content): ,d}")
            print(f"unique chars: {len(unique)}")
            print(f"alphabet: {self.alphabet}")
        return tf_data

    @staticmethod
    def get_file_name(corpus_path, *args, **kwargs):
        return os.path.join(corpus_path, f"ptb.{kwargs['split_type']}.txt")


class Enwiki8(Corpus):
    def __init__(self, corpus_path, split_type='train', *args, **kwargs):
        valid_splits = {"train", "valid"}
        # Assert that the provided split_type is in the set of valid options
        assert split_type in valid_splits, f"Invalid split_type: {split_type}. Must be one of {valid_splits}."
        super().__init__(corpus_path, split_type=split_type, *args, **kwargs)
        self.save_name = f"enwik8_{split_type}"
        print(f"source name: {self.save_name}, length: {self.binary_content_tf.shape[0]}")

    def llr(self, shape):
        raise NotImplementedError

    def download_dataset(self):
        """
        Function to download enwiki8 dataset if not present.
        """
        url = "http://mattmahoney.net/dc/enwik8.zip"
        zip_path = "./data/enwiki8/enwik8.zip"
        if not os.path.exists(zip_path):
            print(f"Downloading {url}")
            os.system(f"wget {url} -O {zip_path}")
            print("Download complete.")
        return zip_path

    @staticmethod
    def read_file(filepath, is_binary=False):
        """
        Reads the enwiki8 dataset from a ZIP file and returns it as a list of characters.
        """
        import zipfile

        with zipfile.ZipFile(filepath, 'r') as zip_ref:
            # Extract the file content
            with zip_ref.open('enwik8') as file:
                content = file.read().decode('utf-8')
        # Return the dataset as a list of characters
        return list(content)

    @staticmethod
    def get_file_name(corpus_path, *args, **kwargs):
        return os.path.join(corpus_path, f"enwik8.zip")


class Text8(Corpus):
    def __init__(self, corpus_path, split_type='train', *args, **kwargs):
        valid_splits = {"train", "valid"}
        # Assert that the provided split_type is in the set of valid options
        self.entropy = 0
        self.q = 27
        assert split_type in valid_splits, f"Invalid split_type: {split_type}. Must be one of {valid_splits}."
        super().__init__(corpus_path, split_type=split_type, *args, **kwargs)
        self.save_name = f"text8_{split_type}"
        length = int(self.binary_content_tf.shape[0]*0.95)
        if split_type == 'train':
            self.binary_content_tf = self.binary_content_tf[:length]
        elif split_type == 'valid':
            self.binary_content_tf = self.binary_content_tf[length:]
        else:
            raise ValueError(f"invalid split_type: {split_type}")

        print(f"source name: {self.save_name}, length: {self.binary_content_tf.shape[0]: ,d}")

    def llr(self, shape):
        raise NotImplementedError

    @staticmethod
    def get_file_name(corpus_path, *args, **kwargs):
        return os.path.join(corpus_path, f"text8")

    def convert_to_binary(self, is_binary=False, use_min_bits=False, use_bits=False):
        content = self.read_file(self.file_name, is_binary=is_binary)
        # print(len(content), len(unique), unique)
        # content = content.replace('<unk>', chr(255))
        unique = np.unique(list(content))
        # print(len(content), len(unique), unique)
        if use_bits:
            self.alphabet = 2
            if not use_min_bits:
                print("8bits")
                binary_content = ''.join(format(ord(c), '08b') for c in content)
            else:
                print("6bits")
                encoded_mapping = {char: format(idx, '06b') for idx, char in enumerate(unique)}
                binary_content = ''.join(encoded_mapping[char] for char in content)

            print(f"{len(binary_content): ,d}")
            tf_data = tf.constant([int(bit) for bit in binary_content], dtype=tf.int32)
        else:
            print("char indices")
            self.alphabet = 27
            encoded_mapping = {char: idx for idx, char in enumerate(unique)}
            char_content = [encoded_mapping[char] for char in content]
            tf_data = tf.constant(char_content, dtype=tf.int32)
            print(f"{len(char_content): ,d}")
            print(f"unique chars: {len(unique)}")
            print(f"alphabet: {self.alphabet}")

        return tf_data


class MNIST(Corpus):
    def __init__(self, corpus_path, split_type='train', *args, **kwargs):
        use_bits = kwargs.get('use_bits', False)
        self.alphabet = 256  # grayscale images: pixel values in [0, 255]
        self.q = 256
        self.entropy = 0
        self.save_name = f"mnist_{split_type}"
        self.index = tf.Variable(0, dtype=tf.int32, trainable=False)
        self.block_length = 1024
        self.image_size = 784

        # Load the raw bytes from the IDX file
        image_file = os.path.join(corpus_path, 'train-images.idx3-ubyte')
        self.binary_content_tf = self.load_and_pad_mnist_images(image_file)

        print(f"[{split_type}] Loaded {self.binary_content_tf.shape[0]} MNIST samples as padded blocks of length {self.block_length}.")

    def load_and_pad_mnist_images(self, filename):
        with open(filename, 'rb') as f:
            _ = struct.unpack('>IIII', f.read(16))  # magic, num_images, rows, cols
            images = np.frombuffer(f.read(), dtype=np.uint8)

        num_images = images.shape[0] // 784
        images = images.reshape((num_images, 784))

        # Pad to 1024 with zeros
        padding = np.zeros((num_images, self.block_length - self.image_size), dtype=np.uint8)
        padded_images = np.concatenate([images, padding], axis=1)

        # Cast to int32 and expand dims to match [batch, N, 1]
        return tf.constant(padded_images[:, :, np.newaxis], dtype=tf.int32)

    def sample_block(self, N, batch):
        assert N == self.block_length, f"Expected block length {self.block_length}, got {N}"
        max_index = tf.shape(self.binary_content_tf)[0]

        if self.index + batch >= max_index:
            self.index.assign(0)
            tf.print("epoch_started with index reset")

        sampled = self.binary_content_tf[self.index:self.index + batch]
        self.index.assign(tf.math.floormod(self.index + batch, max_index))

        # Enforce static shape for @tf.function compatibility
        sampled.set_shape([batch, self.block_length, 1])
        return sampled

    def llr(self, shape):
        raise NotImplementedError



def generate_transition_matrix(order, p0):
    """
    Generate the transition matrix for a k-order Markov chain where the probabilities
    for transitioning from one state to another are based on p0.

    Parameters:
    - order: The order k of the Markov chain.
    - p0: A vector of probabilities for x=0 given each state. Length must be 2^k.

    Returns:
    - transition_matrix: A numpy array of size (2^k, 2^k) where each row sums to 1.
    """
    # Calculate the number of states for a k-order Markov chain
    num_states = 2 ** order

    # Initialize the transition matrix of size 2^k x 2^k with zeros
    transition_matrix = np.zeros((num_states, num_states))

    # Ensure p0 is a numpy array and has the correct length
    p0 = np.array(p0)
    if len(p0) != num_states:
        raise ValueError('Length of p0 must be equal to 2^order')

    # Loop through all possible current states (s)
    for s in range(num_states):
        # Convert state index to its binary representation of length 'order'
        s_bin = f"{s:0{order}b}"

        # Loop through all possible next states (s_prime)
        for s_prime in range(num_states):
            # Convert next state index to its binary representation
            s_prime_bin = f"{s_prime:0{order}b}"

            # Check if s_prime is a valid transition from s
            if s_prime_bin[:-1] == s_bin[1:]:
                # Determine the transition bit x (last bit of s_prime)
                x = int(s_prime_bin[-1])

                # Assign the probability based on x
                if x == 0:
                    transition_matrix[s, s_prime] = p0[s]
                else:
                    transition_matrix[s, s_prime] = 1 - p0[s]

    return transition_matrix


def entropy_rate_markov(P):
    """
    Computes the entropy rate of a Markov chain.

    Parameters:
    P (numpy.ndarray): Transition probability matrix (NxN) of the Markov chain.

    Returns:
    float: Entropy rate of the Markov chain.
    """

    # Ensure P is a square matrix
    n, m = P.shape
    if n != m:
        raise ValueError('Transition matrix P must be square.')

    # Ensure the rows of P sum to 1
    if not np.allclose(P.sum(axis=1), 1):
        raise ValueError('Each row of the transition matrix P must sum to 1.')

    # Compute stationary distribution
    # Find the eigenvector corresponding to eigenvalue 1
    eigvals, eigvecs = np.linalg.eig(P.T)
    stationary_dist = np.real(eigvecs[:, np.isclose(eigvals, 1)].flatten())
    stationary_dist = stationary_dist / stationary_dist.sum()

    # Calculate entropy rate
    entropy = -np.sum(stationary_dist[:, np.newaxis] * P * np.log2(P + (P == 0)))

    return entropy


def entropy_rate_markov_columnwise(P):
    """
    Computes the entropy rate of a first-order Markov chain where rows of P correspond to X_t
    and columns correspond to X_{t-1}.

    Parameters:
    P (numpy.ndarray): Transition probability matrix (NxN) of the Markov chain.

    Returns:
    float: Entropy rate of the Markov chain.
    """

    # Ensure P is a square matrix
    n, m = P.shape
    if n != m:
        raise ValueError('Transition matrix P must be square.')

    # Ensure the columns of P sum to 1 (since P is given as P(X_t | X_{t-1}))
    if not np.allclose(P.sum(axis=0), 1):
        raise ValueError('Each column of the transition matrix P must sum to 1.')

    # Compute stationary distribution: Solve for π such that π = Pπ
    eigvals, eigvecs = np.linalg.eig(P)
    stationary_dist = np.real(eigvecs[:, np.isclose(eigvals, 1)].flatten())
    stationary_dist = stationary_dist / stationary_dist.sum()

    # Compute entropy rate
    entropy = -np.sum(stationary_dist * np.sum(P * np.log2(P + (P == 0)), axis=1))

    return entropy


def compute_entropy(px):
    px = tf.clip_by_value(px, 1e-10, 1.0)
    entropy = -tf.reduce_sum(px * tf.math.log(px))
    return entropy/tf.math.log(2.0)


def compute_stationary_state(joint):
    """
    Computes the stationary distribution over s given a joint distribution tensor self.joint.

    self.joint is assumed to be a numpy array of shape (q, q, q), with dimensions corresponding
    to (x, s_minus, s_plus). The joint distribution represents P(x, s^+ | s^-).

    Returns:
        pi (numpy array): The stationary distribution over s (of length q).
    """
    # Step 1: Marginalize over x to get the transition probability P(s_plus | s_minus)
    # Sum over the x dimension (axis=0)
    P = np.sum(joint, axis=0)  # Now P is of shape (q, q) where P[s_minus, s_plus] = sum_x P(x, s_plus| s_minus)

    # It is a good idea to ensure that each row sums to 1. In case the slices aren't perfectly normalized,
    # we normalize each row.
    row_sums = P.sum(axis=1, keepdims=True)
    # Avoid division by zero if any row is zero (this should not happen if self.joint is well-defined)
    row_sums[row_sums == 0] = 1
    P = P / row_sums

    # Step 2: Solve for the stationary distribution using power iteration.
    # We wantgoogle to find pi such that pi = pi @ P.
    q = P.shape[0]
    pi = np.ones(q) / q  # Start with a uniform distribution.
    tol = 1e-10
    max_iter = 10000

    for _ in range(max_iter):
        new_pi = np.dot(pi, P)
        if np.linalg.norm(new_pi - pi) < tol:
            break
        pi = new_pi

    # Ensure that the distribution is normalized
    pi = pi / np.sum(pi)
    return pi


def entropy(p):
    """Computes the entropy of a probability distribution."""
    p = np.clip(p, 1e-10, 1.0)  # Avoid log(0)
    return -np.sum(p * np.log2(p))


def probability_sum_constraint(p):
    """Constraint to ensure probabilities sum to 1."""
    return np.sum(p) - 1


def generate_fixed_entropy_distribution(q, target_entropy=2.5, tolerance=0.001):
    """
    Generates a probability distribution for an alphabet of size q
    that achieves an entropy close to target_entropy.

    Args:
        q (int): Alphabet size.
        target_entropy (float): Desired entropy value.
        tolerance (float): Allowed deviation from target entropy.

    Returns:
        np.array: Probability distribution that satisfies entropy constraint.
    """
    def entropy_constraint_fixed(p):
        return entropy(p) - target_entropy

    # Initial guess: Assign a dominant probability to one symbol and distribute the rest
    p0_initial = 2**(-target_entropy)  # Approximate dominant probability
    remaining_prob = 1 - p0_initial
    other_probs = np.full(q - 1, remaining_prob / (q - 1))

    initial_p = np.hstack(([p0_initial], other_probs))

    # Constraints: Sum must be 1, entropy must be within tolerance
    constraints = [
        {'type': 'eq', 'fun': probability_sum_constraint},
        {'type': 'eq', 'fun': entropy_constraint_fixed}
    ]

    # Bounds: Probabilities should be between 0 and 1
    bounds = [(1e-10, 1) for _ in range(q)]

    # Solve the optimization problem
    result = minimize(lambda p: 0, initial_p, bounds=bounds, constraints=constraints, method='SLSQP')

    if result.success:
        return result.x
    else:
        return None  # Return None if optimization fails


def generate_strong_memory_emission_uniform(order, high_prob=0.98, low_prob=0.02, n_uncertain_states=5, seed=None):
    """
    Generate a strong-memory emission probability matrix P_x for a k-order Markov source.

    Args:
        order (int): The order of the Markov chain (number of previous bits considered).
        high_prob (float): Probability assigned to the biased symbol (default 0.98).
        low_prob (float): Probability assigned to the less likely symbol (default 0.02).
        n_uncertain_states (int): Number of random states with uniform (0.5/0.5) emissions.
        seed (int or None): Random seed for reproducibility.

    Returns:
        tf.Tensor: Emission probability matrix of shape (2, 2**order).
    """
    if seed is not None:
        np.random.seed(seed)

    num_states = 2 ** order

    # Randomly decide for each state if it's biased towards 0 or 1
    state_bias = np.random.choice([0, 1], size=num_states)

    # Create P_x matrix
    P_x = np.zeros((2, num_states))
    for i, bias in enumerate(state_bias):
        if bias == 0:
            P_x[0, i] = high_prob  # P(x=0 | s)
            P_x[1, i] = low_prob   # P(x=1 | s)
        else:
            P_x[0, i] = low_prob
            P_x[1, i] = high_prob

    # Randomly pick some states to be uncertain (0.5/0.5)
    uncertain_indices = np.random.choice(num_states, size=min(n_uncertain_states, num_states), replace=False)
    for idx in uncertain_indices:
        P_x[0, idx] = 0.5
        P_x[1, idx] = 0.5

    # Convert to TensorFlow tensor
    P_x_tf = tf.constant(P_x, dtype=tf.float64)

    return P_x_tf


def generate_strong_memory_emission(order, high_prob=0.99, low_prob=0.01, seed=42):
    """
    Generate emission matrix P(x|s) with half the states biased toward 0,
    and the other half toward 1. Seed ensures reproducibility.

    Args:
        order (int): Order of the Markov chain.
        high_prob (float): High probability for biased symbol.
        low_prob (float): Low probability for less likely symbol.
        seed (int): Random seed for reproducibility.

    Returns:
        tf.Tensor: Emission probability matrix of shape (2, 2^order).
    """
    num_states = 2 ** order
    np.random.seed(seed)

    # Create a shuffled list of state indices
    all_states = np.arange(num_states)
    np.random.shuffle(all_states)

    # Split into two groups
    group_0 = all_states[:num_states // 2]  # Favor 0
    group_1 = all_states[num_states // 2:]  # Favor 1

    # Initialize P_x
    P_x = np.zeros((2, num_states))

    # Assign probabilities
    for i in range(num_states):
        if i in group_0:
            P_x[0, i] = high_prob  # P(x=0|s)
            P_x[1, i] = low_prob
        else:
            P_x[0, i] = low_prob
            P_x[1, i] = high_prob

    return tf.constant(P_x, dtype=tf.float64)


# ---------------------------------------------------------------------------
# Slepian–Wolf source: memoryless joint source P_{XY}
# ---------------------------------------------------------------------------

class memoryless_sw(Source):
    """
    Memoryless joint source for two-user Slepian–Wolf coding.

    Models two correlated discrete memoryless sources (X, Y) drawn i.i.d.
    from a joint distribution P_{XY} over {0,..,qx-1} × {0,..,qy-1}.

    This is the source model used by `PolarCodeSlepianWolf`.  The full joint
    distribution P_{XY} is stored (not just marginals) so that the polar code
    can propagate **joint beliefs over (X,Y)** throughout the SC tree.

    Parameters
    ----------
    Pxy : array-like of shape [qx, qy], optional
        Joint probability matrix.  Rows index X, columns index Y.
        Will be normalised to sum to 1.
        Default: binary symmetric correlated source with correlation 0.9.

    Attributes
    ----------
    joint_distribution : tf.Tensor  [qx, qy]   — P_{XY}
    Px                 : tf.Tensor  [qx]        — marginal P_X
    Py                 : tf.Tensor  [qy]        — marginal P_Y
    qx, qy             : int                    — alphabet sizes
    q                  : int  = qx (used by polar code for X alphabet)
    """

    def __init__(self, Pxy=None, *args, **kwargs):
        super(memoryless_sw, self).__init__()

        self.type    = "discrete"
        self.entropy = 0
        self.save_name = "memoryless_sw"

        if Pxy is None:
            # Default: binary symmetric correlated source
            # P(X=Y) = 0.9,  P(X≠Y) = 0.1
            Pxy = np.array([[0.45, 0.05],
                             [0.05, 0.45]], dtype=np.float32)

        Pxy_arr = np.array(Pxy, dtype=np.float32)
        Pxy_arr = Pxy_arr / Pxy_arr.sum()  # normalise

        self.joint_distribution = tf.constant(Pxy_arr, dtype=tf.float32)

        self.qx = int(Pxy_arr.shape[0])
        self.qy = int(Pxy_arr.shape[1])
        self.q  = self.qx  # compatibility with existing polar code infrastructure

        # Marginals
        self.Px = tf.reduce_sum(self.joint_distribution, axis=1)  # [qx]
        self.Py = tf.reduce_sum(self.joint_distribution, axis=0)  # [qy]

        # Conditional  P(X | Y)  — shape [qy, qx]  (row = y, col = x)
        Py_col = tf.reshape(self.Py, [self.qy, 1])
        self.Px_given_y = tf.transpose(self.joint_distribution) / (Py_col + 1e-12)

        # Conditional  P(Y | X)  — shape [qx, qy]
        Px_col = tf.reshape(self.Px, [self.qx, 1])
        self.Py_given_x = self.joint_distribution / (Px_col + 1e-12)

        # Theoretical entropies (for reference)
        pxy_flat = tf.reshape(self.joint_distribution, [-1])
        pxy_flat = tf.clip_by_value(pxy_flat, 1e-12, 1.0)
        self.H_XY = float(-tf.reduce_sum(pxy_flat * tf.math.log(pxy_flat)).numpy()
                          / np.log(2))

        px = tf.clip_by_value(self.Px, 1e-12, 1.0)
        self.H_X   = float(-tf.reduce_sum(px * tf.math.log(px)).numpy() / np.log(2))

        py = tf.clip_by_value(self.Py, 1e-12, 1.0)
        self.H_Y   = float(-tf.reduce_sum(py * tf.math.log(py)).numpy() / np.log(2))

        self.H_X_given_Y = self.H_XY - self.H_Y
        self.H_Y_given_X = self.H_XY - self.H_X
        # entropy rate = single-pair entropy for i.i.d.
        self.H_rate_XY = self.H_XY

        print(f'memoryless_sw source:')
        print(f'  H(X)   = {self.H_X:.4f} bits')
        print(f'  H(Y)   = {self.H_Y:.4f} bits')
        print(f'  H(X,Y) = {self.H_XY:.4f} bits')
        print(f'  H(X|Y) = {self.H_X_given_Y:.4f} bits  [min R_X on SW face]')
        print(f'  H(Y|X) = {self.H_Y_given_X:.4f} bits  [min R_Y on SW face]')

    def llr(self, shape):
        """
        Log-likelihood ratio for X (marginal).
        Used for compatibility with existing infrastructure.
        """
        px = tf.clip_by_value(self.Px, 1e-12, 1.0)
        logits = tf.math.log(px[0] / px[1])
        return tf.broadcast_to(logits, shape=shape)

    def sample_block(self, N, batch):
        """
        Sample N i.i.d. pairs (X_j, Y_j) ~ P_{XY} for each of `batch` sequences.

        Sampling method:
          1. Sample X ~ P_X.
          2. Sample Y | X ~ P_{Y|X}.

        Returns
        -------
        X : tf.Tensor [batch, N, 1]  float32  in {0,..,qx-1}
        Y : tf.Tensor [batch, N, 1]  float32  in {0,..,qy-1}
        """
        X_list = []
        Y_list = []

        # Precompute log-probs for X
        log_px = tf.math.log(tf.clip_by_value(self.Px, 1e-12, 1.0))
        log_px_tiled = tf.broadcast_to(
            log_px[tf.newaxis, :], [batch, self.qx]
        )  # [batch, qx]

        log_py_given_x = tf.math.log(
            tf.clip_by_value(self.Py_given_x, 1e-12, 1.0)
        )  # [qx, qy]

        for _ in range(N):
            # Sample X ~ P_X
            x = tf.random.categorical(log_px_tiled, 1, dtype=tf.int32)  # [batch, 1]
            x_int = tf.squeeze(x, axis=1)                                # [batch]

            # Sample Y | X ~ P_{Y|X}
            log_py_x = tf.gather(log_py_given_x, x_int)  # [batch, qy]
            y = tf.random.categorical(log_py_x, 1, dtype=tf.int32)      # [batch, 1]

            X_list.append(tf.cast(x, tf.float32))
            Y_list.append(tf.cast(y, tf.float32))

        X = tf.stack(X_list, axis=1)  # [batch, N, 1]
        Y = tf.stack(Y_list, axis=1)  # [batch, N, 1]
        return X, Y


class markov_sw(Source):
    """
    First-order Markov joint source for two-user Slepian–Wolf coding.

    X is a first-order Markov chain with transition matrix T_X:
        P(X_t = j | X_{t-1} = i) = T_X[i, j]

    Y_t is drawn conditionally on the *current* X_t only (memoryless channel):
        P(Y_t = y | X_t = x) = P_Y_given_X[x, y]

    The joint distribution stored as ``joint_distribution`` is the stationary
    snapshot marginal  P(X_t = x, Y_t = y) = π_x · P_Y_given_X[x, y],
    used by the polar-code leaf tensors (same role as in memoryless_sw).

    Parameters
    ----------
    p_switch : float
        For the default binary symmetric case: probability that X switches
        value between adjacent time steps.  Controls the amount of temporal
        memory (0 → deterministic, 0.5 → i.i.d.).  Ignored when T_X is given.
    p_cross : float
        Crossover probability of the binary symmetric X→Y channel.
        Ignored when P_Y_given_X is given.
    T_X : array-like [qx, qx], optional
        Full transition matrix (rows must sum to 1).
        Overrides p_switch when provided.
    P_Y_given_X : array-like [qx, qy], optional
        Full conditional distribution of Y given X (rows must sum to 1).
        Overrides p_cross when provided.

    Attributes
    ----------
    joint_distribution : tf.Tensor [qx, qy]   stationary P_{XY}
    Px                 : tf.Tensor [qx]        stationary marginal P_X
    Py                 : tf.Tensor [qy]        stationary marginal P_Y
    T_X                : tf.Tensor [qx, qx]   transition matrix
    Py_given_x         : tf.Tensor [qx, qy]   P(Y|X)
    H_X                : float  entropy of stationary X
    H_Y                : float  entropy of stationary Y
    H_XY               : float  entropy of stationary joint (X,Y)
    H_rate_X           : float  entropy rate H(X_t | X_{t-1}), exact
    H_Y_given_X        : float  H(Y_t | X_t) = H_rate(Y|X), exact  [SW min-rate for Y]
    H_rate_XY          : float  H_rate(X,Y) = H_rate_X + H_Y_given_X, exact
    H_rate_Y           : float  H_rate(Y), estimated via HMM forward filter
    H_X_given_Y        : float  H_rate(X|Y) = H_rate_XY - H_rate_Y  [SW min-rate for X]
    """

    def __init__(self, p_switch=0.1, p_cross=0.1,
                 T_X=None, P_Y_given_X=None, *args, **kwargs):
        super(markov_sw, self).__init__()
        self.type      = "discrete"
        self.entropy   = 0
        self.save_name = "markov_sw"

        # ── build transition matrix ───────────────────────────────────────────
        if T_X is None:
            p = float(p_switch)
            T_X = np.array([[1 - p, p],
                            [p, 1 - p]], dtype=np.float32)
        T_X_arr = np.array(T_X, dtype=np.float32)
        T_X_arr = T_X_arr / T_X_arr.sum(axis=1, keepdims=True)

        # ── build P(Y | X) ────────────────────────────────────────────────────
        if P_Y_given_X is None:
            q = float(p_cross)
            P_Y_given_X = np.array([[1 - q, q],
                                    [q, 1 - q]], dtype=np.float32)
        PYX_arr = np.array(P_Y_given_X, dtype=np.float32)
        PYX_arr = PYX_arr / PYX_arr.sum(axis=1, keepdims=True)

        self.qx = int(T_X_arr.shape[0])
        self.qy = int(PYX_arr.shape[1])
        self.q  = self.qx

        self.T_X        = tf.constant(T_X_arr, dtype=tf.float32)   # [qx, qx]
        self.Py_given_x = tf.constant(PYX_arr,  dtype=tf.float32)  # [qx, qy]

        # ── stationary distribution π ─────────────────────────────────────────
        pi = self._stationary_dist(T_X_arr)                         # [qx] numpy

        # ── stationary joint and marginals ────────────────────────────────────
        Pxy_np = pi[:, None] * PYX_arr                              # [qx, qy]
        self.joint_distribution = tf.constant(Pxy_np, dtype=tf.float32)

        self.Px = tf.constant(pi, dtype=tf.float32)                 # [qx]
        self.Py = tf.reduce_sum(self.joint_distribution, axis=0)    # [qy]

        # Conditional P(X | Y) — shape [qy, qx]
        Py_col = tf.reshape(self.Py, [self.qy, 1])
        self.Px_given_y = tf.transpose(self.joint_distribution) / (Py_col + 1e-12)

        # ── entropy of stationary marginals ───────────────────────────────────
        px_np  = np.clip(pi,            1e-12, 1.0)
        py_np  = np.clip(self.Py.numpy(), 1e-12, 1.0)
        pxy_np = np.clip(Pxy_np,        1e-12, 1.0)

        self.H_X  = float(-np.sum(px_np  * np.log2(px_np)))
        self.H_Y  = float(-np.sum(py_np  * np.log2(py_np)))
        self.H_XY = float(-np.sum(pxy_np * np.log2(pxy_np)))

        # ── entropy rate of X: H(X_t | X_{t-1}) ─────────────────────────────
        H_rate_X = 0.0
        for i in range(self.qx):
            row = np.clip(T_X_arr[i], 1e-12, 1.0)
            H_rate_X += float(pi[i]) * float(-np.sum(row * np.log2(row)))
        self.H_rate_X = H_rate_X

        # ── SW rates ──────────────────────────────────────────────────────────
        # H(Y_t | X_t) — exact, since Y|X is memoryless regardless of Markov X
        H_Y_given_X = 0.0
        for x in range(self.qx):
            row = np.clip(PYX_arr[x], 1e-12, 1.0)
            H_Y_given_X += float(pi[x]) * float(-np.sum(row * np.log2(row)))
        self.H_Y_given_X = H_Y_given_X

        # H_rate(X, Y) — exact for this source
        #   H(X_t, Y_t | X_{t-1}) = H(X_t | X_{t-1}) + H(Y_t | X_t)
        #   since Y_t is independent of X_{t-1} given X_t
        self.H_rate_XY = self.H_rate_X + self.H_Y_given_X

        # H_rate(X | Y) = H_rate(X, Y) - H_rate(Y)
        # H_rate(Y) is the entropy rate of Y, which is the output of an HMM
        # with hidden state X_t ~ Markov(T_X) and observation Y_t | X_t ~ PYX.
        # Computed via HMM forward filter (Monte Carlo).
        H_rate_Y = self._compute_H_rate_Y(T_X_arr, PYX_arr, pi)
        self.H_rate_Y = H_rate_Y
        self.H_X_given_Y = self.H_rate_XY - H_rate_Y

        print(f'markov_sw source:')
        print(f'  p_switch              = {p_switch:.4f}')
        print(f'  p_cross               = {p_cross:.4f}')
        print(f'  H(X)                  = {self.H_X:.4f} bits  [stationary]')
        print(f'  H(Y)                  = {self.H_Y:.4f} bits  [stationary]')
        print(f'  H(X,Y)                = {self.H_XY:.4f} bits  [stationary joint]')
        print(f'  H_rate(X)             = {self.H_rate_X:.4f} bits  [H(X_t|X_{{t-1}}), exact]')
        print(f'  H_rate(Y|X)           = {self.H_Y_given_X:.4f} bits  [SW min-rate for Y, exact]')
        print(f'  H_rate(X,Y)           = {self.H_rate_XY:.4f} bits  [entropy rate of (X,Y), exact]')
        print(f'  H_rate(Y)             = {self.H_rate_Y:.4f} bits  [HMM entropy rate of Y]')
        print(f'  H_rate(X|Y)           = {self.H_X_given_Y:.4f} bits  [SW min-rate for X, via HMM]')

    # ── helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _stationary_dist(T):
        """Stationary distribution of row-stochastic matrix T."""
        qx = T.shape[0]
        # Solve (T^T - I) π = 0  subject to Σ π_i = 1
        A = (T.T - np.eye(qx)).astype(np.float64)
        A[-1, :] = 1.0
        b = np.zeros(qx)
        b[-1] = 1.0
        pi = np.linalg.solve(A, b)
        pi = np.clip(pi, 0.0, None)
        pi /= pi.sum()
        return pi.astype(np.float32)

    @staticmethod
    def _compute_H_rate_Y(T_X, PYX, pi, n_steps=200000, burn_in=5000):
        """
        Estimate H_rate(Y) via HMM forward filter on a sampled Y sequence.

        Y is the output of an HMM with hidden Markov chain X ~ T_X and
        memoryless observation channel Y_t | X_t ~ PYX.

        The forward filter maintains alpha_t = P(X_t | Y_{1:t}) and tracks
        log P(Y_t | Y_{1:t-1}) to estimate the entropy rate by the ergodic
        theorem.

        Parameters
        ----------
        T_X    : np.ndarray [qx, qx]  row-stochastic transition of X
        PYX    : np.ndarray [qx, qy]  P(Y|X), rows sum to 1
        pi     : np.ndarray [qx]      stationary distribution of X
        n_steps : int   total length of Monte Carlo trajectory
        burn_in : int   steps discarded before averaging (chain mixing)

        Returns
        -------
        H_rate_Y : float  entropy rate of Y in bits
        """
        rng = np.random.default_rng(0)
        qx  = T_X.shape[0]
        qy  = PYX.shape[1]
        T_X64  = T_X.astype(np.float64)
        PYX64  = PYX.astype(np.float64)
        pi64   = pi.astype(np.float64)

        # Sample a trajectory of Y (via (X,Y) joint)
        # Normalize rows to guard against floating-point drift away from 1.0
        T_X64  = T_X64  / T_X64.sum(axis=1, keepdims=True)
        PYX64  = PYX64  / PYX64.sum(axis=1, keepdims=True)
        pi64   = pi64   / pi64.sum()

        ys = np.empty(n_steps, dtype=np.int32)
        x  = int(rng.choice(qx, p=pi64))
        for t in range(n_steps):
            x      = int(rng.choice(qx, p=T_X64[x]))
            ys[t]  = int(rng.choice(qy, p=PYX64[x]))

        # HMM forward filter — alpha is a row vector over X states
        alpha = pi64.copy()
        alpha /= alpha.sum()

        log_py_sum = 0.0
        count      = 0
        for t in range(n_steps):
            alpha_pred = alpha @ T_X64           # [qx]  predict
            py         = float(alpha_pred @ PYX64[:, ys[t]])  # P(Y_t | Y_{<t})
            py         = max(py, 1e-300)
            lik        = PYX64[:, ys[t]] * alpha_pred
            s          = lik.sum()
            alpha      = lik / s if s > 0 else alpha_pred  # update

            if t >= burn_in:
                log_py_sum += np.log2(py)
                count      += 1

        return -log_py_sum / count

    def llr(self, shape):
        """Log-likelihood ratio for X marginal (compatibility with infrastructure)."""
        px = tf.clip_by_value(self.Px, 1e-12, 1.0)
        logits = tf.math.log(px[0] / px[1])
        return tf.broadcast_to(logits, shape=shape)

    def sample_block(self, N, batch):
        """
        Sample N time steps of the Markov chain X and correlated Y.

        X_1 is drawn from the stationary distribution π.
        X_t | X_{t-1} ~ T_X[X_{t-1}, ·]
        Y_t | X_t     ~ P_Y_given_X[X_t, ·]

        Returns
        -------
        X : tf.Tensor [batch, N, 1]  float32
        Y : tf.Tensor [batch, N, 1]  float32
        """
        log_tx        = tf.math.log(tf.clip_by_value(self.T_X,        1e-12, 1.0))  # [qx,qx]
        log_py_given_x = tf.math.log(tf.clip_by_value(self.Py_given_x, 1e-12, 1.0))  # [qx,qy]

        X_list = []
        Y_list = []

        # Initial state from stationary distribution
        log_pi   = tf.math.log(tf.clip_by_value(self.Px, 1e-12, 1.0))
        log_pi_t = tf.broadcast_to(log_pi[tf.newaxis, :], [batch, self.qx])
        x_prev   = tf.squeeze(
            tf.random.categorical(log_pi_t, 1, dtype=tf.int32), axis=1)  # [batch]

        for _ in range(N):
            # X_t | X_{t-1}
            log_tx_prev = tf.gather(log_tx, x_prev)           # [batch, qx]
            x_curr = tf.squeeze(
                tf.random.categorical(log_tx_prev, 1, dtype=tf.int32), axis=1)  # [batch]

            # Y_t | X_t
            log_py_x = tf.gather(log_py_given_x, x_curr)     # [batch, qy]
            y = tf.squeeze(
                tf.random.categorical(log_py_x, 1, dtype=tf.int32), axis=1)     # [batch]

            X_list.append(tf.cast(x_curr[:, tf.newaxis], tf.float32))  # [batch, 1]
            Y_list.append(tf.cast(y[:, tf.newaxis],      tf.float32))  # [batch, 1]

            x_prev = x_curr

        X = tf.stack(X_list, axis=1)  # [batch, N, 1]
        Y = tf.stack(Y_list, axis=1)  # [batch, N, 1]
        return X, Y


class jointly_markov_sw(Source):
    """
    Jointly first-order Markov source for two-user Slepian–Wolf coding.

    The pair Z_t = (X_t, Y_t) is a first-order Markov chain:

        P(X_t, Y_t | X^{t-1}, Y^{t-1}) = T_Z[z_{t-1},  z_t]

    Both X and Y have direct temporal memory and their dynamics are coupled:
    past Y affects future X and vice versa, unlike markov_sw where only X
    carries memory.

    Default binary parameterization (qx = qy = 2)
    ---------------------------------------------
    The transition is a mixture of "stay" and "resample from stationary π":

        T_Z[z, z'] = (1 - p_switch) * I[z = z']  +  p_switch * π[z']

    The stationary distribution is:

        π_{(x,y)} = p_corr / 2        if x = y   (correlated states)
                  = (1 - p_corr) / 2  if x ≠ y   (anti-correlated states)

    so  P(X_t = Y_t) = p_corr  (controls marginal X-Y correlation)
    and  p_switch  controls the mixing rate (temporal memory).

    Key properties:
    - H(Z_t | Z_{t-1}) has a single-letter closed form.
    - H(X || Y) = H(Z_inf) - H(Y_inf) has NO single-letter formula;
      H(Y_inf) requires forward-backward on the resulting HMM.
    - The NPD estimates H(X || Y) directly from data without this formula.

    Parameters
    ----------
    p_switch : float
        Probability of the joint state changing at each step.
        Small p_switch -> strong temporal memory.  Default 0.1.
    p_corr : float
        Stationary P(X_t = Y_t).  High p_corr -> strong X-Y correlation.
        Default 0.8.
    T_Z : array-like [qz, qz], optional
        Full row-stochastic transition matrix (state z = x*qy + y).
        Overrides p_switch and p_corr.
    """

    def __init__(self, p_switch=0.1, p_corr=0.8,
                 T_Z=None, qx=2, qy=2, *args, **kwargs):
        super(jointly_markov_sw, self).__init__()
        self.type      = "discrete"
        self.entropy   = 0
        self.save_name = "jointly_markov_sw"

        # ── build transition matrix ───────────────────────────────────────────
        if T_Z is None:
            assert qx == 2 and qy == 2, \
                "Default parameterisation only supports binary (qx=qy=2)."
            qz    = qx * qy  # 4
            pi_np = np.array(
                [p_corr / 2 if x == y else (1 - p_corr) / 2
                 for x in range(qx) for y in range(qy)],
                dtype=np.float64)
            p_s    = float(p_switch)
            T_Z_np = np.tile(pi_np * p_s, (qz, 1))
            T_Z_np[np.arange(qz), np.arange(qz)] += 1 - p_s
        else:
            T_Z_np = np.array(T_Z, dtype=np.float64)
            T_Z_np /= T_Z_np.sum(axis=1, keepdims=True)
            qz    = T_Z_np.shape[0]
            qx_qy = int(round(qz ** 0.5))
            assert qx_qy * qx_qy == qz, "T_Z must have qx*qy states."
            qx = qy = qx_qy

        self.qx = qx
        self.qy = qy
        self.q  = qx
        qz      = qx * qy

        self.T_Z = tf.constant(T_Z_np.astype(np.float32), dtype=tf.float32)

        # ── stationary distribution ───────────────────────────────────────────
        if T_Z is None:
            pi = pi_np.astype(np.float32)
        else:
            pi = self._stationary_dist(T_Z_np)
        self.pi_z = tf.constant(pi, dtype=tf.float32)

        # ── stationary joint P(X_t, Y_t) ─────────────────────────────────────
        Pxy_np = np.array([[float(pi[x * qy + y]) for y in range(qy)]
                           for x in range(qx)], dtype=np.float32)
        self.joint_distribution = tf.constant(Pxy_np, dtype=tf.float32)

        self.Px = tf.reduce_sum(self.joint_distribution, axis=1)
        self.Py = tf.reduce_sum(self.joint_distribution, axis=0)

        Py_col          = tf.reshape(self.Py, [qy, 1])
        self.Px_given_y = tf.transpose(self.joint_distribution) / (Py_col + 1e-12)

        # ── stationary marginal entropies ─────────────────────────────────────
        px_np  = np.clip(self.Px.numpy(), 1e-12, 1.0)
        py_np  = np.clip(self.Py.numpy(), 1e-12, 1.0)
        pxy_np = np.clip(Pxy_np,          1e-12, 1.0)

        self.H_X  = float(-np.sum(px_np  * np.log2(px_np)))
        self.H_Y  = float(-np.sum(py_np  * np.log2(py_np)))
        self.H_XY = float(-np.sum(pxy_np * np.log2(pxy_np)))

        # ── joint entropy rate H(Z_t | Z_{t-1}) — exact, single-letter ───────
        pi64     = pi.astype(np.float64)
        T_Z64    = T_Z_np.astype(np.float64)
        H_rate_Z = 0.0
        for z in range(qz):
            row = np.clip(T_Z64[z], 1e-12, 1.0)
            H_rate_Z += pi64[z] * float(-np.sum(row * np.log2(row)))
        self.H_rate_Z  = H_rate_Z
        # entropy rate of the joint (X,Y) process equals H(Z_t | Z_{t-1})
        self.H_rate_XY = H_rate_Z

        # ── SW rate upper bounds ──────────────────────────────────────────────
        # H(X_t | Z_{t-1}, Y_t): upper bound on true H(X || Y)
        # (ignores future Y values available to the SW decoder)
        H_X_giv_Zprev_Yt = 0.0
        for z_prev in range(qz):
            for y in range(qy):
                pxy = np.array([T_Z64[z_prev, x * qy + y] for x in range(qx)])
                p_y = pxy.sum()
                if p_y < 1e-12:
                    continue
                px_giv = np.clip(pxy / p_y, 1e-12, 1.0)
                H_X_giv_Zprev_Yt += (pi64[z_prev] * p_y *
                                     float(-np.sum(px_giv * np.log2(px_giv))))
        self.H_X_given_Y = H_X_giv_Zprev_Yt

        # H(Y_t | Z_{t-1}, X_t): upper bound on true H(Y || X)
        H_Y_giv_Zprev_Xt = 0.0
        for z_prev in range(qz):
            for x in range(qx):
                pxy = np.array([T_Z64[z_prev, x * qy + y] for y in range(qy)])
                p_x = pxy.sum()
                if p_x < 1e-12:
                    continue
                py_giv = np.clip(pxy / p_x, 1e-12, 1.0)
                H_Y_giv_Zprev_Xt += (pi64[z_prev] * p_x *
                                     float(-np.sum(py_giv * np.log2(py_giv))))
        self.H_Y_given_X = H_Y_giv_Zprev_Xt

        print(f'jointly_markov_sw source:')
        print(f'  p_switch                          = {p_switch:.4f}')
        print(f'  p_corr                            = {p_corr:.4f}')
        print(f'  H(X)                              = {self.H_X:.4f} bits  [stationary]')
        print(f'  H(Y)                              = {self.H_Y:.4f} bits  [stationary]')
        print(f'  H(X,Y)                            = {self.H_XY:.4f} bits  [stationary joint]')
        print(f'  H(Z_t | Z_{{t-1}})                  = {self.H_rate_Z:.4f} bits  [exact, single-letter]')
        print(f'  H(X|Y) <= H(X_t | Z_{{t-1}}, Y_t)  = {self.H_X_given_Y:.4f} bits  [SW rate upper bound]')
        print(f'  H(Y|X) <= H(Y_t | Z_{{t-1}}, X_t)  = {self.H_Y_given_X:.4f} bits  [SW rate upper bound]')
        print(f'  (True SW rates have no single-letter formula; NPD estimates them directly.)')

    @staticmethod
    def _stationary_dist(T):
        """Stationary distribution of row-stochastic T."""
        n = T.shape[0]
        A = (T.T - np.eye(n)).astype(np.float64)
        A[-1, :] = 1.0
        b = np.zeros(n)
        b[-1] = 1.0
        pi = np.linalg.solve(A, b)
        pi = np.clip(pi, 0.0, None)
        pi /= pi.sum()
        return pi.astype(np.float32)

    def llr(self, shape):
        """Log-likelihood ratio for X marginal (compatibility)."""
        px = tf.clip_by_value(self.Px, 1e-12, 1.0)
        logits = tf.math.log(px[0] / px[1])
        return tf.broadcast_to(logits, shape=shape)

    def sample_block(self, N, batch):
        """
        Sample N steps of the jointly Markov chain.

        Z_1 ~ pi,  Z_t | Z_{t-1} ~ T_Z[Z_{t-1}, .]
        X_t = Z_t // qy,   Y_t = Z_t % qy

        Returns
        -------
        X : tf.Tensor [batch, N, 1]  float32
        Y : tf.Tensor [batch, N, 1]  float32
        """
        qz     = self.qx * self.qy
        log_TZ = tf.math.log(tf.clip_by_value(self.T_Z,  1e-12, 1.0))
        log_pi = tf.math.log(tf.clip_by_value(self.pi_z, 1e-12, 1.0))

        X_list, Y_list = [], []

        log_pi_t = tf.broadcast_to(log_pi[tf.newaxis, :], [batch, qz])
        z_prev   = tf.squeeze(
            tf.random.categorical(log_pi_t, 1, dtype=tf.int32), axis=1)

        for _ in range(N):
            log_tz_prev = tf.gather(log_TZ, z_prev)
            z_curr      = tf.squeeze(
                tf.random.categorical(log_tz_prev, 1, dtype=tf.int32), axis=1)

            x_curr = z_curr // self.qy
            y_curr = z_curr %  self.qy

            X_list.append(tf.cast(x_curr[:, tf.newaxis], tf.float32))
            Y_list.append(tf.cast(y_curr[:, tf.newaxis], tf.float32))
            z_prev = z_curr

        X = tf.stack(X_list, axis=1)  # [batch, N, 1]
        Y = tf.stack(Y_list, axis=1)  # [batch, N, 1]
        return X, Y