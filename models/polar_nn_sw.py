"""
models/polar_nn_sw.py — Neural two-user Slepian–Wolf polar code.
================================================================

Neural counterpart of PolarCodeSlepianWolf (polar_sw.py).

Architecture mirrors the MAC neural decoder in eitanspi/polar-codes-mac
(neural/ncg_pure_neural.py), adapted from channel coding to SW source coding:

  * Root initialized from joint source prior P_{XY} (not a channel posterior).
  * The structured monotone chain U^i → V^N → U_{i+1}^N is used as in polar_sw.py.
  * Three weight-shared neural tree operations replace the analytical ones:

      calc_left_nn  : (parent_first, parent_second, right) → left
      calc_right_nn : (parent_first, parent_second, left)  → right
      calc_parent_nn: (left, right)                        → parent

  * emb2logits  : embedding → 4 joint logits P(U,V)
  * logits2emb  : 4 log-probs → embedding  (used for leaf init + calc_parent)
  * no_info_emb : learnable "no information" leaf embedding

Training
--------
nsc_loss runs the full monotone-chain graph traversal with teacher forcing
(genie-aided past), collecting cross-entropy at every chain step.
This matches the MAC repo training approach exactly.

Evaluation
----------
eval / forward_eval mirror PolarCodeSlepianWolf with neural graph decoding.
"""

import math
import os
from time import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
from tensorflow.keras.layers import Dense
from tensorflow.keras.models import Sequential
from tensorflow.keras.optimizers import Adam, SGD
import wandb

from models.layers import MeanTensor
from models.polar_sw import _polar_transform_batch, _bit_reversal_perm, _ChainPosition, _h_inv

tf.keras.backend.set_floatx("float32")
_DTYPE = tf.float32
_LOG_HALF    = np.log(0.5)
_LOG_QUARTER = np.log(0.25)


# ---------------------------------------------------------------------------
# MLP helper
# ---------------------------------------------------------------------------
def _make_mlp(in_dim, hidden, out_dim, n_layers=2):
    layers = [Dense(hidden, activation="elu", use_bias=True)]
    for _ in range(n_layers - 1):
        layers.append(Dense(hidden, activation="elu", use_bias=True))
    layers.append(Dense(out_dim, activation=None, use_bias=True))
    return Sequential(layers)


# ---------------------------------------------------------------------------
# Neural CalcParent (gated residual — mirrors ncg_pure_neural.py)
# ---------------------------------------------------------------------------
class NeuralCalcParentSW(Model):
    """
    Gated residual for the calc_parent first-half:

        concat = [left, right]  (B, l, 2d)
        gate      = sigmoid(W_g · concat)
        candidate = ELU(W_c · concat) …
        output    = gate * candidate + (1 - gate) * (left + right) / 2
    """

    def __init__(self, d, hidden, n_layers=2):
        super().__init__()
        self.gate_net = Sequential([
            Dense(hidden, activation="elu", use_bias=True),
            Dense(d,      activation="sigmoid", use_bias=True),
        ])
        # candidate: deeper MLP
        layers = [Dense(hidden, activation="elu", use_bias=True)]
        for _ in range(n_layers - 1):
            layers.append(Dense(hidden, activation="elu", use_bias=True))
        layers.append(Dense(d, activation=None, use_bias=True))
        self.candidate_net = Sequential(layers)

    def call(self, left_emb, right_emb, training=None):
        # left_emb, right_emb: (B, l, d)
        s = tf.shape(left_emb)
        B, l = s[0], s[1]
        concat   = tf.concat([left_emb, right_emb], axis=-1)  # (B, l, 2d)
        c2d      = tf.reshape(concat, [B * l, concat.shape[-1]])
        gate     = self.gate_net(c2d, training=training)       # (B*l, d)
        candidate = self.candidate_net(c2d, training=training) # (B*l, d)
        left_2d  = tf.reshape(left_emb,  [B * l, -1])
        right_2d = tf.reshape(right_emb, [B * l, -1])
        residual = (left_2d + right_2d) * 0.5
        out_2d   = gate * candidate + (1.0 - gate) * residual
        return tf.reshape(out_2d, [B, l, -1])


# ---------------------------------------------------------------------------
# NeuralPolarSlepianWolf
# ---------------------------------------------------------------------------
class NeuralPolarSlepianWolf(Model):
    """
    Neural two-user Slepian–Wolf polar code.

    Parameters
    ----------
    source      : memoryless_sw  (qx=qy=2)
    d           : embedding dimension
    hidden      : hidden width of all MLPs
    n_layers    : depth of check/bit/parent MLPs
    batch       : default batch size
    lr          : initial learning rate
    optimizer   : 'adam' or 'sgd'
    """

    def __init__(self, source, embedding_size=32, hidden_size=64, layers_per_op=2, batch=128, lr=1e-3, optimizer="adam", clip_norm=1.0):
        super().__init__()

        if int(source.qx) != 2 or int(source.qy) != 2:
            raise NotImplementedError(
                "NeuralPolarSlepianWolf supports only binary joint sources."
            )

        self.source      = source
        self.batch       = batch
        self.d           = embedding_size
        self.hidden_size = hidden_size
        self.layers_per_op = layers_per_op
        self.clip_norm   = float(clip_norm)
        d            = embedding_size
        hidden       = hidden_size
        n_layers     = layers_per_op

        # ── Root embedding: maps a constant → joint embedding ────────────
        # (one shared embedding per position, initialized from joint prior)
        self.Ex = Sequential([
            Dense(hidden, activation="elu", use_bias=True),
            Dense(d,      activation=None,  use_bias=True),
        ], name="Ex_root")

        # ── Weight-shared tree operations ────────────────────────────────
        # calc_left:  [parent_first | parent_second | right] (3d) → left (d)
        self.calc_left_nn = _make_mlp(3 * d, hidden, d, n_layers)

        # calc_right: [parent_first | parent_second | left]  (3d) → right (d)
        self.calc_right_nn = _make_mlp(3 * d, hidden, d, n_layers)

        # calc_parent first half: gated residual (left, right) → parent_first
        self.calc_parent_nn = NeuralCalcParentSW(d, hidden, n_layers)

        # calc_parent second half: gated residual (left, right) → parent_second
        # Both halves depend on left AND right — for sources with memory the
        # second-half embedding encodes cross-position correlations that cannot
        # be captured by projecting only the right child.
        self.calc_parent_second_nn = NeuralCalcParentSW(d, hidden, n_layers)

        # ── Decision head and re-embedding ───────────────────────────────
        # combine_nn: [top_down | temp] (2d) → d  (fuses tree context with leaf state)
        # Using concat+project instead of addition gives the network more capacity
        # to distinguish temp information (known variable) from top-down context.
        self.combine_nn = _make_mlp(2 * d, hidden, d, n_layers)

        # emb2logits: d → 4 joint logits  (shared for leaves + calc_parent)
        self.emb2logits = _make_mlp(d, hidden, 4, n_layers)

        # logits2emb: 4 log-probs → d  (leaf init + calc_parent input)
        self.logits2emb = _make_mlp(4, hidden, d, n_layers)

        # Learnable "no information" leaf embedding
        self.no_info_emb = tf.Variable(
            tf.random.normal([d], stddev=0.01), trainable=True,
            name="no_info_emb", dtype=_DTYPE
        )

        # ── Optimizer & metrics ──────────────────────────────────────────
        if optimizer == "adam":
            self.optimizer = Adam(learning_rate=lr)
        elif optimizer == "sgd":
            self.optimizer = SGD(learning_rate=lr)
        else:
            raise ValueError(f"Unknown optimizer '{optimizer}'")

        self.metric_ce = tf.keras.metrics.Mean(name="ce_uv")

    # ----------------------------------------------------------------
    # Save / load helpers
    # ----------------------------------------------------------------
    def _build_networks(self):
        """Run dummy forward passes to ensure all sub-models are built."""
        d = self.d
        self.Ex(tf.zeros((1, 1), dtype=_DTYPE))
        self.calc_left_nn(tf.zeros((1, 3 * d), dtype=_DTYPE))
        self.calc_right_nn(tf.zeros((1, 3 * d), dtype=_DTYPE))
        self.calc_parent_nn(tf.zeros((1, 1, d), dtype=_DTYPE), tf.zeros((1, 1, d), dtype=_DTYPE))
        self.calc_parent_second_nn(tf.zeros((1, 1, d), dtype=_DTYPE), tf.zeros((1, 1, d), dtype=_DTYPE))
        self.combine_nn(tf.zeros((1, 2 * d), dtype=_DTYPE))
        self.emb2logits(tf.zeros((1, d), dtype=_DTYPE))
        self.logits2emb(tf.zeros((1, 4), dtype=_DTYPE))

    def construction_name(self, n):
        group = wandb.run.group if wandb.run is not None else 'local'
        return (
            f'group-{group}_{self.source.save_name}_nt-{n}'
            f'_sw-neural-{self.d}-{self.layers_per_op}x{self.hidden_size}'
        )

    def save_model(self, save_name):
        try:
            print(f"Saving model as artifact '{save_name}' ...")
            if wandb.run is not None:
                save_dir = f"./artifacts/tmp/{wandb.run.name}/"
            else:
                save_dir = f"./artifacts/tmp/{save_name}/"
            os.makedirs(save_dir, exist_ok=True)

            self._build_networks()

            # Sequential / Model subclasses support save_weights
            for name, model in [
                ("ex",                    self.Ex),
                ("calc_left_nn",          self.calc_left_nn),
                ("calc_right_nn",         self.calc_right_nn),
                ("calc_parent_nn",        self.calc_parent_nn),
                ("calc_parent_second_nn", self.calc_parent_second_nn),
                ("combine_nn",            self.combine_nn),
                ("emb2logits",            self.emb2logits),
                ("logits2emb",            self.logits2emb),
            ]:
                path = f"{save_dir}{name}.weights.h5"
                model.save_weights(path)

            # tf.Variable — save as numpy
            np.savez(
                f"{save_dir}extra_weights.npz",
                no_info_emb=self.no_info_emb.numpy(),
            )

            # Save architecture hyperparameters so load_model can reconstruct correctly
            import json as _json
            with open(f"{save_dir}arch_config.json", "w") as _f:
                _json.dump({
                    "embedding_size": self.d,
                    "hidden_size":    self.hidden_size,
                    "layers_per_op":  self.layers_per_op,
                }, _f)

            if wandb.run is not None:
                weights_artifact = wandb.Artifact(save_name, type='model_weights')
                for name in ("ex", "calc_left_nn", "calc_right_nn",
                             "calc_parent_nn", "calc_parent_second_nn",
                             "combine_nn", "emb2logits", "logits2emb"):
                    weights_artifact.add_file(f"{save_dir}{name}.weights.h5")
                weights_artifact.add_file(f"{save_dir}extra_weights.npz")
                weights_artifact.add_file(f"{save_dir}arch_config.json")
                artifact_log = wandb.log_artifact(weights_artifact)
                artifact_log.wait()
                artifact = wandb.run.use_artifact(f"{save_name}:latest")
                print(f"Model saved — artifact name: '{artifact.source_name}'")
            else:
                print(f"Model saved locally to '{save_dir}' (artifact name: '{save_name}')")
        except Exception as e:
            print(f"An error occurred while saving model: {e}")

    def load_model(self, load_path):
        import json as _json

        if wandb.run is not None and wandb.config.get("wandb_mode") == 'online':
            artifact = wandb.use_artifact(load_path, type='model_weights')
            artifact_dir = artifact.download()
        else:
            artifact_dir = f"./artifacts/{load_path}"

        # Restore architecture hyperparameters from saved config (if present)
        arch_cfg_path = f"{artifact_dir}/arch_config.json"
        if os.path.exists(arch_cfg_path):
            with open(arch_cfg_path) as _f:
                arch = _json.load(_f)
            self.d            = arch["embedding_size"]
            self.hidden_size  = arch["hidden_size"]
            self.layers_per_op = arch["layers_per_op"]
            # Rebuild sub-networks with the saved architecture dimensions
            self._init_networks()

        self._build_networks()

        for name, model in [
            ("ex",                    self.Ex),
            ("calc_left_nn",          self.calc_left_nn),
            ("calc_right_nn",         self.calc_right_nn),
            ("calc_parent_nn",        self.calc_parent_nn),
            ("calc_parent_second_nn", self.calc_parent_second_nn),
            ("combine_nn",            self.combine_nn),
            ("emb2logits",            self.emb2logits),
            ("logits2emb",            self.logits2emb),
        ]:
            model.load_weights(f"{artifact_dir}/{name}.weights.h5")

        extra = np.load(f"{artifact_dir}/extra_weights.npz")
        self.no_info_emb.assign(extra["no_info_emb"])
        print(f"Model loaded from '{load_path}' "
              f"(d={self.d}, hidden={self.hidden_size}, layers={self.layers_per_op})")

    # ----------------------------------------------------------------
    # Encoder (identical to PolarCodeSlepianWolf)
    # ----------------------------------------------------------------
    @staticmethod
    def transform(x, N):
        x = np.asarray(x)
        if x.ndim == 1:
            return _polar_transform_batch(x[np.newaxis, :])[0]
        return _polar_transform_batch(x)

    @staticmethod
    def transform_inv(u, N):
        return NeuralPolarSlepianWolf.transform(u, N)  # G_N = G_N^{-1} over GF(2)

    def encode(self, x, y, N):
        return self.transform(x.astype(np.int8), N), \
               self.transform(y.astype(np.int8), N)

    # ----------------------------------------------------------------
    # Chain construction (identical to PolarCodeSlepianWolf)
    # ----------------------------------------------------------------
    @staticmethod
    def _build_chain(N, chain_param):
        i = N // 2 if chain_param is None else int(round(float(chain_param) * N))
        if not (0 <= i <= N):
            raise ValueError(f"chain_param must be in [0, {N}]")
        chain = []
        for j in range(i):
            chain.append(_ChainPosition("U", j))
        for j in range(N):
            chain.append(_ChainPosition("V", j))
        for j in range(i, N):
            chain.append(_ChainPosition("U", j))
        return chain

    # ----------------------------------------------------------------
    # Graph navigation helpers  (mirrors _CompGraphSW._get_path / _step_one)
    # ----------------------------------------------------------------
    @staticmethod
    def _get_path(current, target):
        if current == target:
            return []
        path_up = []
        path_down = []
        c, t = current, target
        while c != t:
            if c > t:
                c >>= 1
                path_up.append(c)
            else:
                path_down.append(t)
                t >>= 1
        path_down.reverse()
        return path_up + path_down

    # ----------------------------------------------------------------
    # Neural tree operations  (mirrors MAC repo neural_comp_graph.py)
    # ----------------------------------------------------------------
    def _neural_calc_left(self, beta, edge_data, training=None):
        """parent + right → left   (eq. 13, neural version)"""
        parent = edge_data[beta]          # (B, 2l, d)
        right  = edge_data[2*beta + 1]    # (B, l,  d)
        s = tf.shape(right)
        B, l = s[0], s[1]
        p_first  = parent[:, :l, :]       # (B, l, d)
        p_second = parent[:, l:, :]       # (B, l, d)
        inp = tf.concat([p_first, p_second, right], axis=-1)   # (B, l, 3d)
        inp_2d = tf.reshape(inp, [B * l, inp.shape[-1]])
        out_2d = self.calc_left_nn(inp_2d, training=training)
        edge_data[2*beta] = tf.reshape(out_2d, [B, l, -1])

    def _neural_calc_right(self, beta, edge_data, training=None):
        """parent + left → right   (eq. 14, neural version)"""
        parent = edge_data[beta]          # (B, 2l, d)
        left   = edge_data[2*beta]        # (B, l,  d)
        s = tf.shape(left)
        B, l = s[0], s[1]
        p_first  = parent[:, :l, :]
        p_second = parent[:, l:, :]
        inp = tf.concat([p_first, p_second, left], axis=-1)    # (B, l, 3d)
        inp_2d = tf.reshape(inp, [B * l, inp.shape[-1]])
        out_2d = self.calc_right_nn(inp_2d, training=training)
        edge_data[2*beta + 1] = tf.reshape(out_2d, [B, l, -1])

    def _neural_calc_parent(self, beta, edge_data, training=None):
        """left + right → parent   (eq. 15, pure neural version)"""
        left  = edge_data[2*beta]         # (B, l, d)
        right = edge_data[2*beta + 1]     # (B, l, d)
        # First half: gated residual
        parent_first  = self.calc_parent_nn(left, right, training=training)
        # Second half: gated residual of (left, right) — depends on BOTH children
        # so cross-position correlations (Markov sources) are correctly encoded.
        parent_second = self.calc_parent_second_nn(left, right, training=training)
        edge_data[beta] = tf.concat([parent_first, parent_second], axis=1)

    def _step_one(self, current, beta, edge_data, training=None):
        if current == beta >> 1:          # going DOWN
            if beta & 1 == 0:
                self._neural_calc_left(current, edge_data, training)
            else:
                self._neural_calc_right(current, edge_data, training)
            return beta
        elif beta == current >> 1:        # going UP — old behaviour
            self._neural_calc_parent(current, edge_data, training)
            return beta
        raise ValueError(f"_step_one: invalid step current={current} beta={beta}")

    def _step_to(self, current, target, edge_data, training=None):
        for beta in self._get_path(current, target):
            current = self._step_one(current, beta, edge_data, training)
        return current

    # ----------------------------------------------------------------
    # Root and leaf embedding helpers
    # ----------------------------------------------------------------
    def _make_root(self, batch, N):
        """
        (B, N, d) joint-source root embedding, bit-reversed so leaf indices
        align with the standard polar butterfly (same as _CompGraphSW init).
        """
        e0 = self.Ex(tf.zeros((batch, 1), dtype=_DTYPE))          # (B, d)
        e0 = tf.tile(tf.expand_dims(e0, 1), [1, N, 1])            # (B, N, d)
        br = _bit_reversal_perm(int(round(np.log2(N))))
        return tf.gather(e0, br, axis=1)                           # (B, N, d)

    def _make_leaf_emb_batch(self, u_vals, v_vals, batch):
        """
        Create (B, d) partially-deterministic leaf embedding.

        Mirrors MAC repo's _make_leaf_emb but vectorised over the batch:
          - both known → deterministic atom at s = u*2+v
          - only u known → uniform over {u*2, u*2+1}
          - only v known → uniform over {v, v+2}
          - neither known → uniform (log(0.25))
        """
        lp = np.full((batch, 4), _LOG_QUARTER, dtype=np.float32)
        u_known = u_vals is not None
        v_known = v_vals is not None

        if u_known and v_known:
            s = (u_vals.astype(np.int32) * 2 + v_vals.astype(np.int32))
            lp[:, :] = -30.0
            lp[np.arange(batch), s] = 0.0
        elif u_known:
            lp[:, :] = -30.0
            idx0 = (u_vals.astype(np.int32) * 2)
            idx1 = idx0 + 1
            lp[np.arange(batch), idx0] = _LOG_HALF
            lp[np.arange(batch), idx1] = _LOG_HALF
        elif v_known:
            lp[:, :] = -30.0
            idx0 = v_vals.astype(np.int32)
            idx1 = idx0 + 2
            lp[np.arange(batch), idx0] = _LOG_HALF
            lp[np.arange(batch), idx1] = _LOG_HALF

        return self.logits2emb(tf.constant(lp, dtype=_DTYPE))      # (B, d)

    # ----------------------------------------------------------------
    # Initialise edge_data for one graph pass
    # ----------------------------------------------------------------
    def _init_edge_data(self, batch, N, training=None):
        n = int(round(np.log2(N)))
        root = self._make_root(batch, N)          # (B, N, d)

        edge_data = [None] * (2 * N)
        edge_data[1] = root

        # Internal edges: learnable "no info" embedding
        no_info = tf.reshape(self.no_info_emb, [1, 1, self.d])
        for beta in range(2, 2 * N):
            level = beta.bit_length() - 1
            size  = N >> level
            edge_data[beta] = tf.tile(no_info, [batch, size, 1])

        # Leaf edges: "no info" (size=1 each)
        for j in range(N):
            leaf_edge = j + N
            edge_data[leaf_edge] = tf.tile(no_info, [batch, 1, 1])

        return edge_data

    # ----------------------------------------------------------------
    # Core graph pass (used for both training and eval)
    # ----------------------------------------------------------------
    def _graph_pass(self, batch, N, chain, u_true_np, v_true_np,
                    tx_u=None, tx_v=None, teacher=True, training=None):
        """
        Run the monotone-chain SC graph pass.

        teacher=True  → genie-aided: all decisions use true values (for nsc_loss).
                        First visit to leaf j stores a PARTIAL embedding (only the
                        currently-decided variable is known); second visit stores
                        the full joint embedding.  This ensures the network learns
                        to use top_down + partial_emb for second-visit decisions,
                        which also gives correct entropy estimates without any
                        extra post-processing.
        teacher=False → real decode: transmitted positions use true values,
                        info positions use argmax of neural logits.

        Returns
        -------
        all_logits : list of (B, 4) tensors at every chain step
        u_hat_np   : (B, N) int8
        v_hat_np   : (B, N) int8
        """
        edge_data = self._init_edge_data(batch, N, training)
        dec_head  = 1
        all_logits = []

        # Track which leaves have been visited (Python dict, resolved at trace time)
        leaf_first_user = {}

        # Pre-build class-component vectors for partial-embedding construction
        _class_u = tf.constant([0, 0, 1, 1], dtype=tf.int32)  # U of class (u,v)
        _class_v = tf.constant([0, 1, 0, 1], dtype=tf.int32)  # V of class (u,v)

        # Only needed for the non-teacher (eval) path
        if not teacher:
            u_hat_np = np.full((batch, N), -1, dtype=np.int32)
            v_hat_np = np.full((batch, N), -1, dtype=np.int32)
        else:
            u_hat_np = v_hat_np = None

        for pos in chain:
            j     = pos.index
            is_u  = (pos.user == "U")

            leaf_edge  = j + N
            target_vtx = leaf_edge >> 1

            dec_head = self._step_to(dec_head, target_vtx, edge_data, training)

            temp     = edge_data[leaf_edge][:, 0, :]

            if leaf_edge & 1 == 0:
                self._neural_calc_left(target_vtx, edge_data, training)
            else:
                self._neural_calc_right(target_vtx, edge_data, training)
            top_down = edge_data[leaf_edge][:, 0, :]

            combined = self.combine_nn(
                tf.concat([top_down, temp], axis=-1), training=training)
            logits   = self.emb2logits(combined, training=training)
            all_logits.append(logits)

            if teacher:
                u_j = tf.cast(u_true_np[:, j], tf.int32)
                v_j = tf.cast(v_true_np[:, j], tf.int32)

                if j not in leaf_first_user:
                    # First visit: store PARTIAL embedding — only the current
                    # variable is known, the paired variable remains uncertain.
                    # This forces the network to learn H(paired | known, top_down)
                    # at the second visit, which is exactly what entropy estimation needs.
                    leaf_first_user[j] = pos.user
                    if is_u:
                        # U_j = u_j known, V_j unknown → P(u_j,0)=P(u_j,1)=0.5
                        valid   = tf.equal(_class_u, tf.reshape(u_j, [-1, 1]))  # (B,4)
                        lp_part = tf.where(valid,
                                           tf.constant(_LOG_HALF, dtype=_DTYPE),
                                           tf.constant(-30.0,     dtype=_DTYPE))
                    else:
                        # V_j = v_j known, U_j unknown → P(0,v_j)=P(1,v_j)=0.5
                        valid   = tf.equal(_class_v, tf.reshape(v_j, [-1, 1]))  # (B,4)
                        lp_part = tf.where(valid,
                                           tf.constant(_LOG_HALF, dtype=_DTYPE),
                                           tf.constant(-30.0,     dtype=_DTYPE))
                    new_emb = self.logits2emb(lp_part, training=training)
                else:
                    # Second visit: both variables now known — store full joint embedding
                    s   = u_j * 2 + v_j
                    lp  = tf.one_hot(s, 4, on_value=0.0, off_value=-30.0, dtype=_DTYPE)
                    new_emb = self.logits2emb(lp, training=training)
            else:
                if is_u and tx_u is not None and tx_u[j]:
                    u_hat_np[:, j] = u_true_np[:, j]
                elif not is_u and tx_v is not None and tx_v[j]:
                    v_hat_np[:, j] = v_true_np[:, j]
                else:
                    lp = logits.numpy()
                    if is_u:
                        lp0 = np.logaddexp(lp[:, 0], lp[:, 1])
                        lp1 = np.logaddexp(lp[:, 2], lp[:, 3])
                    else:
                        lp0 = np.logaddexp(lp[:, 0], lp[:, 2])
                        lp1 = np.logaddexp(lp[:, 1], lp[:, 3])
                    bit = (lp1 > lp0).astype(np.int32)
                    if is_u:
                        u_hat_np[:, j] = bit
                    else:
                        v_hat_np[:, j] = bit
                u_j = u_hat_np[:, j] if u_hat_np[0, j] >= 0 else None
                v_j = v_hat_np[:, j] if v_hat_np[0, j] >= 0 else None
                new_emb = self._make_leaf_emb_batch(u_j, v_j, batch)

            edge_data[leaf_edge] = new_emb[:, tf.newaxis, :]

        return all_logits, u_hat_np, v_hat_np

    # ----------------------------------------------------------------
    # NSC Loss  (graph traversal with teacher forcing)
    # ----------------------------------------------------------------
    def nsc_loss(self, batch, N, u_true_np, v_true_np, chain_param=None, training=None):
        """
        Cross-entropy loss over all 2N chain steps (genie-aided).
        Loss normalised by N so it converges to H(X,Y) in nats.
        """
        chain = self._build_chain(N, chain_param)
        all_logits, _, _ = self._graph_pass(
            batch, N, chain, u_true_np, v_true_np,
            teacher=True, training=training
        )
        logits_stacked = tf.stack(all_logits, axis=1)   # (B, 2N, 4)
        # Marginal CE: at each step, predict only the current user's bit.
        # Logit ordering: 0→(U=0,V=0), 1→(U=0,V=1), 2→(U=1,V=0), 3→(U=1,V=1)
        lu0 = tf.math.reduce_logsumexp(logits_stacked[:, :, :2], axis=-1)  # (B,2N) U=0
        lu1 = tf.math.reduce_logsumexp(logits_stacked[:, :, 2:], axis=-1)  # (B,2N) U=1
        lv0 = tf.math.reduce_logsumexp(
            tf.gather(logits_stacked, [0, 2], axis=-1), axis=-1)            # (B,2N) V=0
        lv1 = tf.math.reduce_logsumexp(
            tf.gather(logits_stacked, [1, 3], axis=-1), axis=-1)            # (B,2N) V=1
        is_u = np.array([pos.user == "U" for pos in chain])                 # (2N,) bool
        is_u_tf = tf.constant(is_u, dtype=tf.bool)[None, :]                 # (1,2N)
        l0 = tf.where(is_u_tf, lu0, lv0)                                    # (B,2N)
        l1 = tf.where(is_u_tf, lu1, lv1)                                    # (B,2N)
        marg_logits = tf.stack([l0, l1], axis=-1)                           # (B,2N,2)
        u_tgts = np.stack(
            [u_true_np[:, pos.index] for pos in chain], axis=1).astype(np.int32)
        v_tgts = np.stack(
            [v_true_np[:, pos.index] for pos in chain], axis=1).astype(np.int32)
        targets = tf.constant(
            np.where(is_u[None, :], u_tgts, v_tgts), dtype=tf.int32)       # (B,2N)
        ce = tf.keras.losses.sparse_categorical_crossentropy(
            targets, marg_logits, from_logits=True
        )                                                                    # (B,2N)
        return tf.reduce_mean(tf.reduce_sum(ce, axis=1)) / float(N)

    # ----------------------------------------------------------------
    # Training step  (numpy pre-processing → @tf.function inner step)
    # ----------------------------------------------------------------
    def train_step(self, train_batch, N, chain_param=None):
        X_tf, Y_tf = self.source.sample_block(N=N, batch=train_batch)
        x_np = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
        y_np = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
        u_tf = tf.constant(_polar_transform_batch(x_np).astype(np.int32))
        v_tf = tf.constant(_polar_transform_batch(y_np).astype(np.int32))
        loss = self._train_step_tf(u_tf, v_tf, N, chain_param)
        self.metric_ce.update_state(loss)
        return {"loss": float(loss.numpy())}

    @tf.function
    def _train_step_tf(self, u_true, v_true, N, chain_param):
        """
        Compiled training step.  Traced once per (N, chain_param, batch_size).
        The Python loop over `chain` is unrolled into a static TF graph,
        eliminating per-step Python overhead.
        """
        batch = u_true.shape[0]
        chain = self._build_chain(N, chain_param)
        with tf.GradientTape() as tape:
            all_logits, _, _ = self._graph_pass(
                batch, N, chain, u_true, v_true, teacher=True, training=True
            )
            logits_stacked = tf.stack(all_logits, axis=1)   # (B, 2N, 4)
            # Logit ordering: 0→(U=0,V=0), 1→(U=0,V=1), 2→(U=1,V=0), 3→(U=1,V=1)
            u_tgts = tf.stack(
                [tf.cast(u_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)                                                         # (B,2N)
            v_tgts = tf.stack(
                [tf.cast(v_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)                                                         # (B,2N)

            # --- Marginal CE at ALL positions for the variable being decided ---
            # At each step, we compute the marginal probability of the deciding
            # variable by summing out the other variable from the 4-class logits.
            # This directly optimizes what the rate check measures: H(U_j|past)
            # or H(V_j|past).  Using joint CE at second visits allows the network
            # to "cheat" by outputting a correlated P(U,V) without conditioning
            # on the known variable from temp, leading to low joint CE but
            # high marginal entropy.
            lu0 = tf.math.reduce_logsumexp(logits_stacked[:, :, :2], axis=-1) # (B,2N) U=0
            lu1 = tf.math.reduce_logsumexp(logits_stacked[:, :, 2:], axis=-1) # (B,2N) U=1
            lv0 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [0, 2], axis=-1), axis=-1)           # (B,2N) V=0
            lv1 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [1, 3], axis=-1), axis=-1)           # (B,2N) V=1
            is_u_tf = tf.constant(
                [pos.user == "U" for pos in chain], dtype=tf.bool)[None, :]   # (1,2N)
            marg_logits = tf.stack([tf.where(is_u_tf, lu0, lv0),
                                    tf.where(is_u_tf, lu1, lv1)], axis=-1)    # (B,2N,2)
            marg_targets = tf.where(is_u_tf, u_tgts, v_tgts)                  # (B,2N)
            ce = tf.keras.losses.sparse_categorical_crossentropy(
                marg_targets, marg_logits, from_logits=True
            )                                                                   # (B,2N)

            loss = tf.reduce_mean(tf.reduce_sum(ce, axis=1)) / float(N)
        grads = tape.gradient(loss, self.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, self.clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return loss

    # ----------------------------------------------------------------
    # Training loop  (follows PolarCodeNNOpsQAry.train style)
    # ----------------------------------------------------------------
    def train(self, train_block_length=16, train_batch=64, num_iters=5000,
              logging_freq=200, lr_decay=0.99995, min_lr=8e-5, chain_param=None,
              rate_check_freq=1000, rate_check_batch=200,
              load_nsc_path=None, save_model=False, saving_freq=3600):
        """Train the neural tree-operation modules."""
        N = train_block_length
        n = int(round(np.log2(N)))

        if load_nsc_path is not None:
            self.load_model(load_nsc_path)

        # theoretical SW rates from source
        H_X      = float(self.source.H_X)
        H_Y      = float(self.source.H_Y)
        H_XY     = float(self.source.H_XY)
        H_X_Y    = float(self.source.H_X_given_Y)
        H_Y_X    = float(self.source.H_Y_given_X)
        # For Markov sources, Rx_chain + Ry_chain converges to the entropy RATE
        # H_rate(X,Y), not the single-letter H(X_t, Y_t).  All source classes
        # expose H_rate_XY; fall back to H_XY for i.i.d. sources without it.
        H_XY_rate = float(getattr(self.source, 'H_rate_XY', H_XY))

        print(f"\n=== NeuralPolarSlepianWolf training: N={N}, iters={num_iters} ===")
        print(f"  Theory: H(X)={H_X:.4f}  H(Y)={H_Y:.4f}  H(X,Y)={H_XY:.4f}  "
              f"H(X|Y)={H_X_Y:.4f}  H(Y|X)={H_Y_X:.4f}  [bits]")
        print()

        self.metric_ce.reset_state()
        t = time()
        t_save = time()

        for k in range(num_iters):
            r = self.train_step(train_batch, N, chain_param=chain_param)

            new_lr = max(float(self.optimizer.learning_rate) * lr_decay, min_lr)
            self.optimizer.learning_rate.assign(new_lr)

            if k % logging_freq == 0 or k == num_iters - 1:
                if wandb.run is not None:
                    wandb.log({
                        "iter_sw": k,
                        "loss":    float(r['loss']),
                        "lr":      float(self.optimizer.learning_rate),
                    })
                print(
                    f"  iter {k+1:5d}/{num_iters} | "
                    f"loss={r['loss']:.5f} | "
                    f"lr={float(self.optimizer.learning_rate):.2e} | "
                    f"elapsed={time()-t:.1f}s"
                )
                self.metric_ce.reset_state()
                t = time()

            if (k + 1) % rate_check_freq == 0 or k == num_iters - 1:
                stats = self.estimate_synthetic_entropies(
                    n, rate_check_batch, rate_check_batch, chain_param
                )
                Rx = stats["Rx_chain"]
                Ry = stats["Ry_chain"]
                if wandb.run is not None:
                    wandb.log({
                        "iter_sw":   k,
                        "Rx_chain":  Rx,
                        "Ry_chain":  Ry,
                        "sum_chain": Rx + Ry,
                    })
                print(
                    f"  [rate check @ iter {k+1}]  "
                    f"Rx_chain={Rx:.4f} | Ry_chain={Ry:.4f} | "
                    f"sum={Rx+Ry:.4f} (theory H(X,Y)_rate={H_XY_rate:.4f})"
                )

            if save_model and k % saving_freq == 0: #(time() - t_save >= saving_freq):
                self.save_model(self.construction_name(n))
                t_save = time()

        if save_model:
            self.save_model(self.construction_name(n))

        print("Training done.\n")

    # ----------------------------------------------------------------
    # Entropy estimation (genie-aided, for code design)
    # ----------------------------------------------------------------
    def estimate_synthetic_entropies(self, n, batch, mc_design, chain_param=None):
        """
        Estimate H(U_j | past) and H(V_j | past) using the trained neural decoder
        with genie-aided past.  Returns design stats matching PolarCodeSlepianWolf.
        """
        N       = 1 << n
        chain   = self._build_chain(N, chain_param)
        n_batches = max(1, int(math.ceil(mc_design / batch)))

        Hu_acc = np.zeros(N, dtype=np.float64)
        Hv_acc = np.zeros(N, dtype=np.float64)

        for _ in range(n_batches):
            X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
            x_np = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
            y_np = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
            u_np = _polar_transform_batch(x_np)
            v_np = _polar_transform_batch(y_np)

            all_logits, _, _ = self._graph_pass(
                batch, N, chain, u_np, v_np, teacher=True, training=False
            )

            # For each position: compute entropy per sample, then average over batch
            for logits, pos in zip(all_logits, chain):
                j  = pos.index
                lp = tf.nn.log_softmax(logits, axis=-1).numpy()  # (B, 4)

                if pos.user == "U":
                    # marginalise V for each sample
                    lpu0 = np.logaddexp(lp[:, 0], lp[:, 1])  # (B,) log P(U=0|past)
                    lpu1 = np.logaddexp(lp[:, 2], lp[:, 3])  # (B,) log P(U=1|past)
                    pu0  = np.clip(np.exp(lpu0), 1e-12, 1.0)
                    pu1  = np.clip(np.exp(lpu1), 1e-12, 1.0)
                    hu   = -(pu0 * np.log(pu0) + pu1 * np.log(pu1)) / np.log(2)  # (B,)
                    Hu_acc[j] += float(np.mean(hu))
                else:
                    # marginalise U for each sample
                    lpv0 = np.logaddexp(lp[:, 0], lp[:, 2])  # (B,) log P(V=0|past)
                    lpv1 = np.logaddexp(lp[:, 1], lp[:, 3])  # (B,) log P(V=1|past)
                    pv0  = np.clip(np.exp(lpv0), 1e-12, 1.0)
                    pv1  = np.clip(np.exp(lpv1), 1e-12, 1.0)
                    hv   = -(pv0 * np.log(pv0) + pv1 * np.log(pv1)) / np.log(2)  # (B,)
                    Hv_acc[j] += float(np.mean(hv))

        # Each position was visited exactly once per batch → divide by n_batches
        Hu = Hu_acc / n_batches
        Hv = Hv_acc / n_batches
        return {
            "Hu": Hu, "Hv": Hv,
            "Rx_chain": float(np.mean(Hu)),
            "Ry_chain": float(np.mean(Hv)),
            "N": N,
        }

    # ----------------------------------------------------------------
    # Code construction  (identical logic to PolarCodeSlepianWolf)
    # ----------------------------------------------------------------
    def construct_code(self, n, rate_margin, chain_param, mc_design, batch,
                       target_fer=None):
        stats    = self.estimate_synthetic_entropies(n, batch, mc_design, chain_param)
        N        = stats["N"]
        Hu       = stats["Hu"]
        Hv       = stats["Hv"]
        Rx_chain = float(stats["Rx_chain"])
        Ry_chain = float(stats["Ry_chain"])
        eps      = 1e-12
        slope    = Ry_chain / max(Rx_chain, eps)

        # indices sorted by descending entropy (best candidates to transmit first)
        sort_u = np.argsort(-Hu)
        sort_v = np.argsort(-Hv)

        if target_fer is not None:
            # ── Mode 2: MAP-error-based FER targeting ─────────────────────────────
            # The neural network cannot represent near-zero entropies precisely
            # (finite logit range), so H_neural[j] >> H_analytical[j] for truly
            # frozen positions.  Using H[j] directly as proxy (as in polar_sw.py)
            # therefore grossly overestimates the frozen-set error → design
            # transmits far too many bits → actual FER ≈ 0.
            #
            # Fix: use h⁻¹(H[j]) — the MAP error probability — which is much
            # smaller for inflated near-zero entropies and is a direct estimate of
            # the per-position decision error independent of entropy scaling.
            pe_u = np.array([_h_inv(float(Hu[j])) for j in sort_u])
            pe_v = np.array([_h_inv(float(Hv[j])) for j in sort_v])

            # suffix[kx] = Σ_{j=kx}^{N-1} pe[j]  (FER proxy when |Ax|=kx)
            suffix_u = np.append(np.cumsum(pe_u[::-1])[::-1], 0.0)
            suffix_v = np.append(np.cumsum(pe_v[::-1])[::-1], 0.0)

            # Phase 1: binary search along fixed slope
            lo, hi = 0, N
            while lo < hi:
                mid = (lo + hi) // 2
                ky_mid = min(N, int(round(mid * slope)))
                if suffix_u[mid] + suffix_v[ky_mid] <= target_fer:
                    hi = mid
                else:
                    lo = mid + 1

            kx = lo
            ky = min(N, int(round(kx * slope)))
            predicted_fer = float(suffix_u[kx] + suffix_v[ky])

            # Phase 2: fallback 1D search when kx=N forces slope boundary
            if predicted_fer > target_fer and kx == N:
                lo_ky, hi_ky = ky, N
                while lo_ky < hi_ky:
                    mid_ky = (lo_ky + hi_ky) // 2
                    if suffix_v[mid_ky] <= target_fer:
                        hi_ky = mid_ky
                    else:
                        lo_ky = mid_ky + 1
                ky = lo_ky
                predicted_fer = float(suffix_v[ky])   # suffix_u[N] = 0

            if predicted_fer > target_fer:
                print(f"  [WARNING] target_fer={target_fer:.2e} not achievable "
                      f"even at kx=N, ky=N — using full rate. "
                      f"Predicted FER={predicted_fer:.2e}")
            else:
                print(f"  [FER design] target={target_fer:.2e} | "
                      f"predicted proxy={predicted_fer:.2e} | "
                      f"kx={kx}/{N} ({kx/N:.4f}) | ky={ky}/{N} ({ky/N:.4f})")

            Rx = kx / N
            Ry = ky / N
            rate_margin_used = float(Rx - Rx_chain)

        else:
            # ── Mode 1: fixed rate_margin (original behaviour) ────────────────
            rate_margin = 0.0 if rate_margin is None else float(rate_margin)
            Rx = min(max(Rx_chain + rate_margin, 0.0), 1.0)
            Ry = min(max(Ry_chain + rate_margin * slope, 0.0), 1.0)
            kx = max(0, min(N, int(round(Rx * N))))
            ky = max(0, min(N, int(round(Ry * N))))
            predicted_fer = None
            rate_margin_used = float(rate_margin)

        Ax = np.sort(sort_u[:kx])
        Ay = np.sort(sort_v[:ky])

        return {
            "Hu": Hu, "Hv": Hv, "Ax": Ax, "Ay": Ay,
            "Rx_chain":      Rx_chain,
            "Ry_chain":      Ry_chain,
            "slope":         float(slope),
            "rate_margin":   rate_margin_used,
            "Rx_design":     float(kx / N),
            "Ry_design":     float(ky / N),
            "predicted_fer": predicted_fer,
        }

    # ----------------------------------------------------------------
    # Neural SC decode (one batch)
    # ----------------------------------------------------------------
    def decode_block_batch_neural(self, u_true, v_true, Ax, Ay, N, chain_param=None):
        batch_size = u_true.shape[0]
        chain = self._build_chain(N, chain_param)

        tx_u = np.zeros(N, dtype=bool)
        tx_v = np.zeros(N, dtype=bool)
        tx_u[np.array(Ax, dtype=np.int64)] = True
        tx_v[np.array(Ay, dtype=np.int64)] = True

        _, u_hat_np, v_hat_np = self._graph_pass(
            batch_size, N, chain,
            u_true_np=u_true,
            v_true_np=v_true,
            tx_u=tx_u, tx_v=tx_v,
            teacher=False, training=False,
        )

        u_hat = u_hat_np.astype(np.int8)
        v_hat = v_hat_np.astype(np.int8)
        x_hat = self.transform_inv(u_hat, N)
        y_hat = self.transform_inv(v_hat, N)
        return {"u_hat": u_hat, "v_hat": v_hat, "x_hat": x_hat, "y_hat": y_hat}

    # ----------------------------------------------------------------
    # Forward eval (one Monte Carlo batch)
    # ----------------------------------------------------------------
    def forward_eval(self, batch, N, Ax, Ay, chain_param=None):
        X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
        x = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
        y = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
        u, v = self.encode(x, y, N)

        dec = self.decode_block_batch_neural(u, v, Ax, Ay, N, chain_param)

        x_err = (dec["x_hat"] != x).astype(np.float64)
        y_err = (dec["y_hat"] != y).astype(np.float64)
        block_err = np.logical_or(
            np.any(x_err > 0, axis=1), np.any(y_err > 0, axis=1)
        ).astype(np.float64)

        return {
            "ber_x": float(np.mean(x_err)),
            "ber_y": float(np.mean(y_err)),
            "ber":   float(np.mean(np.concatenate([x_err.ravel(), y_err.ravel()]))),
            "fer":   float(np.mean(block_err)),
        }

    # ----------------------------------------------------------------
    # Evaluation loop  (mirrors PolarCodeSlepianWolf.eval)
    # ----------------------------------------------------------------
    def eval(self, Ns, chain_param=None, rate_margin=0.0, batch=100,
             mc_length=10000, mc_design=500, load_nsc_path=None, target_fer=None):
        if load_nsc_path is not None:
            self.load_model(load_nsc_path)
        results = []

        for n in Ns:
            N = 1 << n
            i = N // 2 if chain_param is None else int(round(float(chain_param) * N))
            if not (0 <= i <= N):
                raise ValueError(f"chain_param must be in [0, {N}]")

            mode = f"target_fer={target_fer:.2e}" if target_fer is not None \
                   else f"rate_margin={rate_margin}"
            print(f"\n=== NeuralPolarSlepianWolf eval: n={n}, N={N}, "
                  f"chain_param={i}, {mode} ===")

            t0     = time()
            design = self.construct_code(n, rate_margin, chain_param, mc_design, batch,
                                         target_fer=target_fer)
            design_time = time() - t0

            Ax = design["Ax"]; Ay = design["Ay"]
            print(
                f"Natural chain rates   : Rx≈{design['Rx_chain']:.4f}, "
                f"Ry≈{design['Ry_chain']:.4f}, slope≈{design['slope']:.4f}"
            )
            print(f"Rate margin           : dR={design['rate_margin']:.4f}")
            print(
                f"Chosen operating rates: Rx={design['Rx_design']:.4f}, "
                f"Ry={design['Ry_design']:.4f}"
            )
            print(f"Transmitted indices   : |Ax|={len(Ax)}/{N}, |Ay|={len(Ay)}/{N}")

            n_batches = max(1, int(math.ceil(mc_length / batch)))
            ber_x_vals, ber_y_vals, ber_vals, fer_vals = [], [], [], []

            t1 = time()
            for t in range(n_batches):
                stats = self.forward_eval(batch, N, Ax, Ay, chain_param=chain_param)
                ber_x_vals.append(stats["ber_x"])
                ber_y_vals.append(stats["ber_y"])
                ber_vals.append(stats["ber"])
                fer_vals.append(stats["fer"])

                if (t + 1) % max(1, n_batches // 10) == 0 or t == n_batches - 1:
                    print(
                        f"  progress {t+1:4d}/{n_batches:4d} | "
                        f"BER={np.mean(ber_vals):.3e}  FER={np.mean(fer_vals):.3e}"
                    )

            mc_time = time() - t1
            res = {
                "n": n, "N": N, "chain_param": i,
                "Rx_chain":      float(design["Rx_chain"]),
                "Ry_chain":      float(design["Ry_chain"]),
                "slope":         float(design["slope"]),
                "rate_margin":   float(design["rate_margin"]),
                "Rx_design":     float(design["Rx_design"]),
                "Ry_design":     float(design["Ry_design"]),
                "predicted_fer": design["predicted_fer"],
                "ber_x":         float(np.mean(ber_x_vals)),
                "ber_y":         float(np.mean(ber_y_vals)),
                "ber":           float(np.mean(ber_vals)),
                "fer":           float(np.mean(fer_vals)),
                "design_time_sec": float(design_time),
                "mc_time_sec":     float(mc_time),
            }
            results.append(res)

            if wandb.run is not None:
                log_dict = {
                    "N":           N,
                    "n":           n,
                    "Rx_chain":    res["Rx_chain"],
                    "Ry_chain":    res["Ry_chain"],
                    "Rx_design":   res["Rx_design"],
                    "Ry_design":   res["Ry_design"],
                    "rate_margin": res["rate_margin"],
                    "ber_x":       res["ber_x"],
                    "ber_y":       res["ber_y"],
                    "ber":         res["ber"],
                    "fer":         res["fer"],
                }
                if res["predicted_fer"] is not None:
                    log_dict["predicted_fer"] = res["predicted_fer"]
                wandb.log(log_dict)

            print(
                f"Done N={N}: design {design_time:.1f}s | mc {mc_time:.1f}s | "
                f"BERx={res['ber_x']:.3e} BERy={res['ber_y']:.3e} "
                f"BER={res['ber']:.3e} FER={res['fer']:.3e}"
            )

        return results


# =============================================================================
# Batched neural graph — flat float32 buffer, all P paths simultaneously
# =============================================================================

class _NeuralGraphSW_L:
    """
    Neural analogue of _CompGraphSW_L (from polar_sw.py).

    Stores all P path embeddings in a single flat numpy buffer of shape
    (P, total, d), where total = sum of edge sizes across the binary tree.
    Pre-computed _off[beta] / _sz[beta] arrays locate each edge.

    Neural tree operations call the model's weight-shared MLPs, convert
    their output back to numpy, and write it into the flat buffer in-place.
    Path selection is a single numpy fancy-index on self.flat — the same
    one-call approach used by the analytical _CompGraphSW_L.select_paths.
    """

    def __init__(self, n: int, P: int, d: int,
                 calc_left_nn, calc_right_nn, calc_parent_nn, calc_parent_second_nn):
        N = 1 << n
        self.n = n; self.N = N; self.P = P; self.d = d
        self._calc_left_nn          = calc_left_nn
        self._calc_right_nn         = calc_right_nn
        self._calc_parent_nn        = calc_parent_nn
        self._calc_parent_second_nn = calc_parent_second_nn

        # Pre-compute edge offsets and sizes (same as _CompGraphSW_L)
        _off = np.zeros(2 * N, dtype=np.intp)
        _sz  = np.zeros(2 * N, dtype=np.intp)
        off  = 0
        for beta in range(1, 2 * N):
            level      = beta.bit_length() - 1
            size       = N >> level
            _off[beta] = off
            _sz[beta]  = size
            off       += size
        self._off   = _off
        self._sz    = _sz
        self.total  = int(off)   # = N * (n + 1)

        # Single flat buffer  (P, total, d)
        self.flat    = np.zeros((P, self.total, d), dtype=np.float32)
        self.dec_head = 1

    # ── Convenience slice accessors ──────────────────────────────────────────
    def _e(self, beta: int) -> np.ndarray:
        """Return (P, sz, d) view for edge beta."""
        o, s = int(self._off[beta]), int(self._sz[beta])
        return self.flat[:, o:o + s, :]

    def _ew(self, beta: int, val: np.ndarray) -> None:
        """Write (P, sz, d) array val into edge beta."""
        o, s = int(self._off[beta]), int(self._sz[beta])
        self.flat[:, o:o + s, :] = val

    # ── Neural tree operations ────────────────────────────────────────────────
    def calc_left(self, beta: int) -> None:
        parent = self._e(beta)         # (P, 2l, d)
        right  = self._e(2 * beta + 1) # (P, l, d)
        P, l   = self.P, right.shape[1]
        inp = np.concatenate([parent[:, :l, :], parent[:, l:, :], right], axis=-1)
        out = self._calc_left_nn(
            tf.constant(inp.reshape(P * l, -1), dtype=_DTYPE), training=False
        ).numpy().reshape(P, l, self.d)
        self._ew(2 * beta, out)

    def calc_right(self, beta: int) -> None:
        parent = self._e(beta)         # (P, 2l, d)
        left   = self._e(2 * beta)     # (P, l, d)
        P, l   = self.P, left.shape[1]
        inp = np.concatenate([parent[:, :l, :], parent[:, l:, :], left], axis=-1)
        out = self._calc_right_nn(
            tf.constant(inp.reshape(P * l, -1), dtype=_DTYPE), training=False
        ).numpy().reshape(P, l, self.d)
        self._ew(2 * beta + 1, out)

    def calc_parent(self, beta: int) -> None:
        left  = self._e(2 * beta)       # (P, l, d)
        right = self._e(2 * beta + 1)   # (P, l, d)
        P, l  = self.P, left.shape[1]
        left_tf  = tf.constant(left,  dtype=_DTYPE)
        right_tf = tf.constant(right, dtype=_DTYPE)
        pf = self._calc_parent_nn(left_tf, right_tf, training=False).numpy()
        ps = self._calc_parent_second_nn(left_tf, right_tf, training=False).numpy()
        self._ew(beta, np.concatenate([pf, ps], axis=1))

    # ── Tree navigation — identical logic to _CompGraphSW_L ─────────────────
    def _get_path(self, current: int, target: int):
        if current == target:
            return []
        path_up, path_down = [], []
        c, t = current, target
        while c != t:
            if c > t:
                c >>= 1
                path_up.append(c)
            else:
                path_down.append(t)
                t >>= 1
        path_down.reverse()
        return path_up + path_down

    def _step_one(self, beta: int) -> None:
        current = self.dec_head
        if current == beta >> 1:
            if beta & 1 == 0:
                self.calc_left(current)
            else:
                self.calc_right(current)
            self.dec_head = beta
        elif beta == current >> 1:
            self.calc_parent(current)
            self.dec_head = beta

    def step_to(self, target: int) -> None:
        if self.dec_head == target:
            return
        for beta in self._get_path(self.dec_head, target):
            self._step_one(beta)
        self.dec_head = target

    # ── Path selection — single numpy fancy-index on the flat buffer ─────────
    def select_paths(self, sel_idx: np.ndarray) -> None:
        self.flat = self.flat[sel_idx]


# =============================================================================
# Neural SCL decoder for two-user Slepian–Wolf
# =============================================================================

class NeuralPolarSlepianWolf_list(NeuralPolarSlepianWolf):
    """
    List-decoding extension of NeuralPolarSlepianWolf.

    At eval time, maintains ``list_size`` parallel paths per block via the
    _NeuralGraphSW_L batched neural graph: all B×L paths advance through the
    polar tree in lock-step using the same weight-shared MLPs, and path
    selection at frozen positions is a single numpy fancy-index on the flat
    embedding buffer — the neural analogue of PolarCodeSlepianWolf_list_fast.

    Training, entropy estimation, and code design are inherited unchanged from
    NeuralPolarSlepianWolf.  Only ``forward_eval`` (and hence ``eval``) uses
    the list decoder.

    Parameters
    ----------
    list_size      : number of candidate paths  (L)
    use_crc        : 1 = CRC-aided path selection at end, 0 = PM-argmax
    crc_len        : CRC width in bits (used when use_crc=1)
    sscl_threshold : SSCL fast-path threshold; frozen positions where every
                     path entropy < threshold skip the expensive path-copy
                     and take the MAP bit (set 0.0 to disable)
    """

    def __init__(self, source, embedding_size=32, hidden_size=64,
                 layers_per_op=2, batch=128, lr=1e-3, optimizer="adam",
                 clip_norm=1.0, list_size=4, use_crc=0, crc_len=8, sscl_threshold=0.0):
        super().__init__(source, embedding_size, hidden_size, layers_per_op,
                         batch, lr, optimizer, clip_norm)
        self.list_size      = int(list_size)
        self.use_crc        = int(use_crc)
        self.crc_len        = int(crc_len)
        self.sscl_threshold = float(sscl_threshold)

    # ── CRC helper ───────────────────────────────────────────────────────────
    @staticmethod
    def _compute_crc(x_bits, crc_len):
        import binascii as _bc
        n   = len(x_bits)
        pad = (8 - n % 8) % 8
        padded = np.concatenate([x_bits.astype(np.uint8),
                                  np.zeros(pad, dtype=np.uint8)])
        return _bc.crc32(np.packbits(padded).tobytes()) & ((1 << crc_len) - 1)

    # ── Vectorised leaf-embedding for P paths ────────────────────────────────
    def _leaf_emb_batch(self, u_hat_j: np.ndarray, v_hat_j: np.ndarray) -> np.ndarray:
        """
        Compute (P, d) leaf embeddings for a single polar position.

        u_hat_j, v_hat_j : (P,) int8 arrays; -1 means that variable is unknown.
        Handles each path independently (some may know U only, V only, both, neither).
        Returns numpy float32 (P, d).
        """
        P  = len(u_hat_j)
        lp = np.full((P, 4), _LOG_QUARTER, dtype=np.float32)

        u_k    = u_hat_j >= 0
        v_k    = v_hat_j >= 0
        both   = u_k & v_k
        only_u = u_k & ~v_k
        only_v = ~u_k & v_k

        if both.any():
            s   = u_hat_j[both].astype(np.int32) * 2 + v_hat_j[both].astype(np.int32)
            lp[both] = -30.0
            lp[np.nonzero(both)[0], s] = 0.0

        if only_u.any():
            idx0 = u_hat_j[only_u].astype(np.int32) * 2
            rows = np.nonzero(only_u)[0]
            lp[only_u] = -30.0
            lp[rows, idx0]     = np.float32(_LOG_HALF)
            lp[rows, idx0 + 1] = np.float32(_LOG_HALF)

        if only_v.any():
            idx0 = v_hat_j[only_v].astype(np.int32)
            rows = np.nonzero(only_v)[0]
            lp[only_v] = -30.0
            lp[rows, idx0]     = np.float32(_LOG_HALF)
            lp[rows, idx0 + 2] = np.float32(_LOG_HALF)

        return self.logits2emb(tf.constant(lp, dtype=_DTYPE)).numpy()  # (P, d)

    # ── Batched SCL decode ────────────────────────────────────────────────────
    def _scl_decode_nn_batch(self, u_true, v_true, tx_u, tx_v, chain_param):
        """
        SCL decode for a full batch of B blocks, L paths each.

        Graph buffer shape : (B·L, total, d)
        State arrays shape : (B·L, N)   — slot b*L+l is path l of block b
        Path metrics shape : (B·L,)

        Mirrors _scl_decode_batch from PolarCodeSlepianWolf_list_fast but uses
        learned neural tree ops (calc_left_nn / calc_right_nn / calc_parent_nn)
        instead of the analytical tensor-convolution ops.
        """
        B, N  = u_true.shape
        n     = int(round(np.log2(N)))
        chain = self._build_chain(N, chain_param)
        L     = self.list_size
        BL    = B * L

        # ── Build BL-path neural graph ────────────────────────────────────────
        graph = _NeuralGraphSW_L(
            n=n, P=BL, d=self.d,
            calc_left_nn=self.calc_left_nn,
            calc_right_nn=self.calc_right_nn,
            calc_parent_nn=self.calc_parent_nn,
            calc_parent_second_nn=self.calc_parent_second_nn,
        )

        # Root: identical for all BL paths (same source prior)
        root_np = self._make_root(BL, N).numpy()  # (BL, N, d)
        o1      = int(graph._off[1])
        graph.flat[:, o1:o1 + N, :] = root_np

        # All other edges: "no information" embedding, broadcast over BL
        no_info = self.no_info_emb.numpy()[np.newaxis, np.newaxis, :]  # (1,1,d)
        for beta in range(2, 2 * N):
            o, s = int(graph._off[beta]), int(graph._sz[beta])
            graph.flat[:, o:o + s, :] = no_info

        # ── State arrays (BL, N) ─────────────────────────────────────────────
        u_hat = np.full((BL, N), -1, dtype=np.int8)
        v_hat = np.full((BL, N), -1, dtype=np.int8)

        # Path metrics — only path 0 of each block is active initially
        pm = np.full(BL, -np.inf, dtype=np.float64)
        for b in range(B):
            pm[b * L] = 0.0

        bl_idx   = np.arange(BL)
        b_idx    = np.arange(B)
        block_of = np.repeat(b_idx, L)   # block_of[bl] = bl // L

        # ── Main decode loop ──────────────────────────────────────────────────
        for pos in chain:
            user      = pos.user
            leaf_idx  = pos.index
            leaf_edge = leaf_idx + N
            is_tx     = bool(tx_u[leaf_idx] if user == "U" else tx_v[leaf_idx])
            lo        = int(graph._off[leaf_edge])   # flat offset of this leaf (size=1)

            # Advance all BL paths to the parent of this leaf
            target_vertex = leaf_edge >> 1
            graph.step_to(target_vertex)

            # Bottom-up: save current leaf embedding before overwriting
            temp_np = graph.flat[:, lo, :].copy()    # (BL, d)

            # Top-down: write into flat[:, lo, :] via calc_left / calc_right
            if leaf_edge & 1 == 0:
                graph.calc_left(target_vertex)
            else:
                graph.calc_right(target_vertex)
            top_down_np = graph.flat[:, lo, :]        # (BL, d)

            # Combined embedding → 4 joint logits → marginal log-probs
            combined = self.combine_nn(
                tf.constant(np.concatenate([top_down_np, temp_np], axis=-1),
                            dtype=_DTYPE), training=False
            ).numpy()                                  # (BL, d)
            logits_np = self.emb2logits(
                tf.constant(combined, dtype=_DTYPE), training=False
            ).numpy()                                  # (BL, 4)  unnormalised

            if user == "U":
                lp0 = np.logaddexp(logits_np[:, 0], logits_np[:, 1])
                lp1 = np.logaddexp(logits_np[:, 2], logits_np[:, 3])
            else:
                lp0 = np.logaddexp(logits_np[:, 0], logits_np[:, 2])
                lp1 = np.logaddexp(logits_np[:, 1], logits_np[:, 3])
            tot  = np.logaddexp(lp0, lp1)
            lp0 -= tot
            lp1 -= tot
            log_marg = np.stack([lp0, lp1], axis=1)   # (BL, 2) normalised

            if is_tx:
                # ── Known bit: same for all L paths of each block ─────────────
                bit_b  = (u_true[:, leaf_idx] if user == "U"
                          else v_true[:, leaf_idx]).astype(np.intp)  # (B,)
                bit_bl = bit_b[block_of]                              # (BL,)
                pm += log_marg[bl_idx, bit_bl]

                if user == "U":
                    u_hat[:, leaf_idx] = bit_bl.astype(np.int8)
                else:
                    v_hat[:, leaf_idx] = bit_bl.astype(np.int8)

            else:
                # ── Frozen position ──────────────────────────────────────────
                ent_bl = (
                    -(np.clip(np.exp(lp0), 1e-12, 1.0) * lp0 / np.log(2)
                      + np.clip(np.exp(lp1), 1e-12, 1.0) * lp1 / np.log(2))
                ).reshape(B, L)

                if self.sscl_threshold > 0.0 and np.max(ent_bl) < self.sscl_threshold:
                    # SSCL fast-path: MAP decision, no path copy
                    lm_bl   = log_marg.reshape(B, L, 2)
                    map_bit = (lm_bl[:, :, 1] > lm_bl[:, :, 0]).astype(np.int8).ravel()
                    pm += log_marg[bl_idx, map_bit.astype(np.intp)]
                    if user == "U":
                        u_hat[:, leaf_idx] = map_bit
                    else:
                        v_hat[:, leaf_idx] = map_bit
                else:
                    # Full branch-and-prune: 2L candidates per block
                    pm_bl   = pm.reshape(B, L)
                    lm_bl   = log_marg.reshape(B, L, 2)
                    cand_pm = np.concatenate([
                        pm_bl + lm_bl[:, :, 0],
                        pm_bl + lm_bl[:, :, 1],
                    ], axis=1)                              # (B, 2L)

                    sel      = np.argsort(cand_pm, axis=1)[:, ::-1][:, :L]
                    sel_path = sel % L                      # source path within block
                    sel_bit  = (sel // L).astype(np.int8)  # decided bit
                    flat_sel = (b_idx[:, None] * L + sel_path).ravel()  # (BL,)

                    # Rearrange graph and state in one flat fancy-index each
                    graph.select_paths(flat_sel)
                    u_hat = u_hat[flat_sel]
                    v_hat = v_hat[flat_sel]
                    pm    = cand_pm[b_idx[:, None], sel].ravel()

                    if user == "U":
                        u_hat[:, leaf_idx] = sel_bit.ravel()
                    else:
                        v_hat[:, leaf_idx] = sel_bit.ravel()

            # Update leaf embedding for the current position across all BL paths
            graph.flat[:, lo, :] = self._leaf_emb_batch(
                u_hat[:, leaf_idx], v_hat[:, leaf_idx]
            )

        # ── Select best surviving path per block (optionally CRC-aided) ───────
        pm_bl = pm.reshape(B, L)
        best  = np.argmax(pm_bl, axis=1)   # (B,)

        if self.use_crc:
            x_true_all  = self.transform_inv(u_true, N)                      # (B, N)
            u_hat_blk   = u_hat.reshape(B, L, N)
            x_hat_all   = self.transform_inv(
                u_hat_blk.reshape(B * L, N), N
            ).reshape(B, L, N)                                                # (B, L, N)
            for b in range(B):
                crc_ref = self._compute_crc(x_true_all[b], self.crc_len)
                for l in np.argsort(pm_bl[b])[::-1]:
                    if self._compute_crc(x_hat_all[b, l], self.crc_len) == crc_ref:
                        best[b] = l
                        break

        best_flat  = b_idx * L + best          # (B,) flat indices of best paths
        u_hat_best = u_hat[best_flat]           # (B, N)
        v_hat_best = v_hat[best_flat]           # (B, N)
        x_hat      = self.transform_inv(u_hat_best, N)
        y_hat      = self.transform_inv(v_hat_best, N)
        return {"u_hat": u_hat_best, "v_hat": v_hat_best,
                "x_hat": x_hat, "y_hat": y_hat}

    # ── Override forward_eval to use the list decoder ────────────────────────
    def forward_eval(self, batch, N, Ax, Ay, chain_param=None):
        X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
        x = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
        y = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
        u, v = self.encode(x, y, N)

        tx_u = np.zeros(N, dtype=bool)
        tx_v = np.zeros(N, dtype=bool)
        tx_u[np.array(Ax, dtype=np.int64)] = True
        tx_v[np.array(Ay, dtype=np.int64)] = True

        dec   = self._scl_decode_nn_batch(u, v, tx_u, tx_v, chain_param)
        x_err = (dec["x_hat"] != x).astype(np.float64)
        y_err = (dec["y_hat"] != y).astype(np.float64)
        block_err = np.logical_or(
            np.any(x_err > 0, axis=1), np.any(y_err > 0, axis=1)
        ).astype(np.float64)

        return {
            "ber_x": float(np.mean(x_err)),
            "ber_y": float(np.mean(y_err)),
            "ber":   float(np.mean(np.concatenate([x_err.ravel(), y_err.ravel()]))),
            "fer":   float(np.mean(block_err)),
        }

    # ── Override eval to show list-decode parameters in the header ───────────
    def eval(self, Ns, chain_param=None, rate_margin=0.0, batch=100,
             mc_length=10000, mc_design=500, load_nsc_path=None, target_fer=None):
        if load_nsc_path is not None:
            self.load_model(load_nsc_path)
        results = []

        for n in Ns:
            N = 1 << n
            i = N // 2 if chain_param is None else int(round(float(chain_param) * N))
            if not (0 <= i <= N):
                raise ValueError(f"chain_param must be in [0, {N}]")

            mode = (f"target_fer={target_fer:.2e}" if target_fer is not None
                    else f"rate_margin={rate_margin}")
            print(f"\n=== NeuralPolarSlepianWolf_list eval: n={n}, N={N}, "
                  f"chain_param={i}, L={self.list_size}, "
                  f"use_crc={self.use_crc}, sscl_thr={self.sscl_threshold}, "
                  f"{mode} ===")

            t0     = time()
            design = self.construct_code(n, rate_margin, chain_param, mc_design, batch,
                                         target_fer=target_fer)
            design_time = time() - t0

            Ax = design["Ax"]; Ay = design["Ay"]
            print(
                f"Natural chain rates   : Rx≈{design['Rx_chain']:.4f}, "
                f"Ry≈{design['Ry_chain']:.4f}, slope≈{design['slope']:.4f}"
            )
            print(f"Rate margin           : dR={design['rate_margin']:.4f}")
            print(
                f"Chosen operating rates: Rx={design['Rx_design']:.4f}, "
                f"Ry={design['Ry_design']:.4f}"
            )
            print(f"Transmitted indices   : |Ax|={len(Ax)}/{N}, |Ay|={len(Ay)}/{N}")

            n_batches = max(1, int(math.ceil(mc_length / batch)))
            ber_x_vals, ber_y_vals, ber_vals, fer_vals = [], [], [], []

            t1 = time()
            for t in range(n_batches):
                stats = self.forward_eval(batch, N, Ax, Ay, chain_param=chain_param)
                ber_x_vals.append(stats["ber_x"])
                ber_y_vals.append(stats["ber_y"])
                ber_vals.append(stats["ber"])
                fer_vals.append(stats["fer"])

                if (t + 1) % max(1, n_batches // 10) == 0 or t == n_batches - 1:
                    print(
                        f"  progress {t+1:4d}/{n_batches:4d} | "
                        f"BER={np.mean(ber_vals):.3e}  FER={np.mean(fer_vals):.3e}"
                    )

            mc_time = time() - t1
            res = {
                "n": n, "N": N, "chain_param": i,
                "list_size":     self.list_size,
                "Rx_chain":      float(design["Rx_chain"]),
                "Ry_chain":      float(design["Ry_chain"]),
                "slope":         float(design["slope"]),
                "rate_margin":   float(design["rate_margin"]),
                "Rx_design":     float(design["Rx_design"]),
                "Ry_design":     float(design["Ry_design"]),
                "predicted_fer": design["predicted_fer"],
                "ber_x":         float(np.mean(ber_x_vals)),
                "ber_y":         float(np.mean(ber_y_vals)),
                "ber":           float(np.mean(ber_vals)),
                "fer":           float(np.mean(fer_vals)),
                "design_time_sec": float(design_time),
                "mc_time_sec":     float(mc_time),
            }
            results.append(res)

            if wandb.run is not None:
                log_dict = {
                    "N":           N, "n": n,
                    "Rx_chain":    res["Rx_chain"],
                    "Ry_chain":    res["Ry_chain"],
                    "Rx_design":   res["Rx_design"],
                    "Ry_design":   res["Ry_design"],
                    "rate_margin": res["rate_margin"],
                    "ber_x":       res["ber_x"],
                    "ber_y":       res["ber_y"],
                    "ber":         res["ber"],
                    "fer":         res["fer"],
                }
                if res["predicted_fer"] is not None:
                    log_dict["predicted_fer"] = res["predicted_fer"]
                wandb.log(log_dict)

            print(
                f"Done N={N}: design {design_time:.1f}s | mc {mc_time:.1f}s | "
                f"BERx={res['ber_x']:.3e} BERy={res['ber_y']:.3e} "
                f"BER={res['ber']:.3e} FER={res['fer']:.3e}"
            )

        return results

# =============================================================================
# NeuralPolarSlepianWolf_old  — backward-compatibility alias
# =============================================================================

class NeuralPolarSlepianWolf_old(NeuralPolarSlepianWolf):
    """
    Drop-in alias for NeuralPolarSlepianWolf kept for loading pre-existing
    model artifacts.  The base class already uses the correct _step_one
    (calc_parent on the current node), so this subclass adds no changes.
    """
    pass


# =============================================================================
# NeuralPolarSlepianWolf_positional — position + tree-level aware embeddings
# =============================================================================

class NeuralPolarSlepianWolf_positional(NeuralPolarSlepianWolf):
    """
    Improved NeuralPolarSlepianWolf with sinusoidal encodings at two places:

    1. Root (polar-position encoding)  — same as the previous fix
    2. Every tree node (tree-level encoding)  — NEW

    Why two encodings are needed for Markov sources
    ------------------------------------------------
    The root positional encoding helps differentiate polar positions (e.g.
    position 0 = XOR of all bits ~ 0 entropy vs position N-1 = last bit
    ~ 1 bit), but it only injects positional signal at the very start of
    the tree traversal.

    The deeper problem for large N with Markov sources is that the
    weight-shared check/bit-node MLPs must simultaneously handle:

    * Low tree levels  (ℓ = 1..4): combining *correlated* bit-pairs —
      the Markov chain's correlation length is ~1/p_switch ≈ 10 steps,
      so bits 2..16 apart are still strongly correlated.
    * High tree levels (ℓ = 5+):  combining nearly-*independent* block
      halves — the correlation has decayed, operations approach i.i.d.

    These are structurally different operations.  With shared weights and
    no level signal the network settles at a compromise that is wrong for
    both regimes, leading to sum_chain >> H_rate_Z even after many iters.

    Fix
    ---
    A sinusoidal embedding of the tree level ℓ = floor(log2(beta)) is
    **added** to each input tensor before it enters calc_left_nn,
    calc_right_nn, and calc_parent_nn.  This lets the same MLP weights
    produce *level-conditioned* outputs without changing architecture
    input/output sizes.

    The level embedding uses the same sinusoidal formula as the positional
    encoding and is modulated by learned lvl_scale / lvl_bias (initialised
    near zero so the perturbation starts small).  Since beta is a Python
    integer at TF trace time, the level embedding becomes a TF constant —
    zero runtime overhead.

    Both encodings generalise to any N without retraining.
    """

    def __init__(self, source, embedding_size=32, hidden_size=64,
                 layers_per_op=2, batch=128, lr=1e-3, optimizer="adam",
                 clip_norm=1.0):
        super().__init__(source, embedding_size, hidden_size, layers_per_op,
                         batch, lr, optimizer, clip_norm)
        d = self.d
        # ── Positional encoding at the root ──────────────────────────────
        self.pos_scale = tf.Variable(
            tf.ones([d], dtype=_DTYPE) * 0.05, trainable=True,
            name="pos_scale", dtype=_DTYPE,
        )
        self.pos_bias = tf.Variable(
            tf.zeros([d], dtype=_DTYPE), trainable=True,
            name="pos_bias", dtype=_DTYPE,
        )
        # ── Level encoding at every tree node ────────────────────────────
        self.lvl_scale = tf.Variable(
            tf.ones([d], dtype=_DTYPE) * 0.05, trainable=True,
            name="lvl_scale", dtype=_DTYPE,
        )
        self.lvl_bias = tf.Variable(
            tf.zeros([d], dtype=_DTYPE), trainable=True,
            name="lvl_bias", dtype=_DTYPE,
        )

    # ----------------------------------------------------------------
    # Shared sinusoidal helper (positions OR levels)
    # ----------------------------------------------------------------
    @staticmethod
    def _build_sinusoidal(N, d):
        """Sinusoidal encoding for N positions, shape (N, d).

        Works for both polar-position indices (N = block length) and
        tree-level indices (N = log2(block_length) + 1).
        Computed from numpy at TF trace time → tf.constant, zero overhead.
        """
        positions = np.arange(N, dtype=np.float32)[:, None]      # (N, 1)
        half_d    = d // 2
        freqs     = 1.0 / (10000.0 ** (
            np.arange(half_d, dtype=np.float32) / max(1, half_d)
        ))                                                        # (half_d,)
        angles    = positions * freqs[None, :]                    # (N, half_d)
        sin_part  = np.sin(angles)
        cos_part  = np.cos(angles)
        if d % 2 == 0:
            emb = np.concatenate([sin_part, cos_part], axis=1)   # (N, d)
        else:
            emb = np.concatenate(
                [sin_part, cos_part, np.zeros((N, 1), dtype=np.float32)], axis=1
            )
        return tf.constant(emb, dtype=_DTYPE)

    # ----------------------------------------------------------------
    # Root embedding  (positional encoding — same as before)
    # ----------------------------------------------------------------
    def _make_root(self, batch, N):
        """Root embedding augmented with position-specific sinusoidal encodings."""
        e0   = self.Ex(tf.zeros((batch, 1), dtype=_DTYPE))       # (B, d)
        e0   = tf.tile(tf.expand_dims(e0, 1), [1, N, 1])         # (B, N, d)
        br   = _bit_reversal_perm(int(round(np.log2(N))))
        root = tf.gather(e0, br, axis=1)                          # (B, N, d)

        sin_emb = self._build_sinusoidal(N, self.d)               # (N, d)
        pos_emb = sin_emb * self.pos_scale + self.pos_bias        # (N, d)
        return root + pos_emb[tf.newaxis, :, :]                   # (B, N, d)

    # ----------------------------------------------------------------
    # Level embedding helper
    # ----------------------------------------------------------------
    def _get_level_emb(self, beta):
        """Return a (d,) level embedding for tree node beta.

        beta is always a Python int at TF trace time, so the result is a
        TF constant multiplied by the learnable lvl_scale / lvl_bias.
        """
        level  = int(beta).bit_length() - 1                       # Python int
        d      = self.d
        half_d = d // 2
        freqs  = 1.0 / (10000.0 ** (
            np.arange(half_d, dtype=np.float32) / max(1, half_d)
        ))
        angle   = float(level) * freqs                            # (half_d,)
        sin_p   = np.sin(angle)
        cos_p   = np.cos(angle)
        if d % 2 == 0:
            emb_np = np.concatenate([sin_p, cos_p])               # (d,)
        else:
            emb_np = np.concatenate([sin_p, cos_p, [0.0]])[:d]
        emb = tf.constant(emb_np, dtype=_DTYPE)                   # (d,) constant
        return emb * self.lvl_scale + self.lvl_bias               # (d,)

    # ----------------------------------------------------------------
    # Overridden tree operations — inject level embedding into inputs
    # ----------------------------------------------------------------
    def _neural_calc_left(self, beta, edge_data, training=None):
        """parent + right → left, with tree-level conditioning."""
        lvl_emb  = self._get_level_emb(beta)                      # (d,)
        parent   = edge_data[beta]                                 # (B, 2l, d)
        right    = edge_data[2 * beta + 1]                        # (B, l,  d)
        s = tf.shape(right)
        B, l = s[0], s[1]
        p_first  = parent[:, :l, :] + lvl_emb                    # (B, l, d)
        p_second = parent[:, l:, :] + lvl_emb
        right_lv = right             + lvl_emb
        inp      = tf.concat([p_first, p_second, right_lv], axis=-1)  # (B, l, 3d)
        inp_2d   = tf.reshape(inp, [B * l, inp.shape[-1]])
        out_2d   = self.calc_left_nn(inp_2d, training=training)
        edge_data[2 * beta] = tf.reshape(out_2d, [B, l, -1])

    def _neural_calc_right(self, beta, edge_data, training=None):
        """parent + left → right, with tree-level conditioning."""
        lvl_emb  = self._get_level_emb(beta)                      # (d,)
        parent   = edge_data[beta]                                 # (B, 2l, d)
        left     = edge_data[2 * beta]                            # (B, l,  d)
        s = tf.shape(left)
        B, l = s[0], s[1]
        p_first  = parent[:, :l, :] + lvl_emb
        p_second = parent[:, l:, :] + lvl_emb
        left_lv  = left             + lvl_emb
        inp      = tf.concat([p_first, p_second, left_lv], axis=-1)   # (B, l, 3d)
        inp_2d   = tf.reshape(inp, [B * l, inp.shape[-1]])
        out_2d   = self.calc_right_nn(inp_2d, training=training)
        edge_data[2 * beta + 1] = tf.reshape(out_2d, [B, l, -1])

    def _neural_calc_parent(self, beta, edge_data, training=None):
        """left + right → parent, with tree-level conditioning."""
        lvl_emb = self._get_level_emb(beta)                       # (d,)
        left    = edge_data[2 * beta]                             # (B, l, d)
        right   = edge_data[2 * beta + 1]                        # (B, l, d)
        left_lv  = left  + lvl_emb
        right_lv = right + lvl_emb
        parent_first  = self.calc_parent_nn(left_lv, right_lv, training=training)
        parent_second = self.calc_parent_second_nn(left_lv, right_lv, training=training)
        edge_data[beta] = tf.concat([parent_first, parent_second], axis=1)

    # ----------------------------------------------------------------
    # Save / load  (persist all four extra variables)
    # ----------------------------------------------------------------
    def save_model(self, save_name):
        """Extend base save to persist pos_scale/bias and lvl_scale/bias."""
        try:
            if wandb.run is not None:
                save_dir = f"./artifacts/tmp/{wandb.run.name}/"
            else:
                save_dir = f"./artifacts/tmp/{save_name}/"
            os.makedirs(save_dir, exist_ok=True)
            self._build_networks()
            for name, model in [
                ("ex",                    self.Ex),
                ("calc_left_nn",          self.calc_left_nn),
                ("calc_right_nn",         self.calc_right_nn),
                ("calc_parent_nn",        self.calc_parent_nn),
                ("calc_parent_second_nn", self.calc_parent_second_nn),
                ("combine_nn",            self.combine_nn),
                ("emb2logits",            self.emb2logits),
                ("logits2emb",            self.logits2emb),
            ]:
                model.save_weights(f"{save_dir}{name}.weights.h5")
            np.savez(
                f"{save_dir}extra_weights.npz",
                no_info_emb=self.no_info_emb.numpy(),
                pos_scale=self.pos_scale.numpy(),
                pos_bias=self.pos_bias.numpy(),
                lvl_scale=self.lvl_scale.numpy(),
                lvl_bias=self.lvl_bias.numpy(),
            )
            import json as _json
            with open(f"{save_dir}arch_config.json", "w") as _f:
                _json.dump({
                    "embedding_size": self.d,
                    "hidden_size":    self.hidden_size,
                    "layers_per_op":  self.layers_per_op,
                    "class":          "NeuralPolarSlepianWolf_positional",
                }, _f)
            if wandb.run is not None:
                weights_artifact = wandb.Artifact(save_name, type="model_weights")
                for name in ("ex", "calc_left_nn", "calc_right_nn",
                             "calc_parent_nn", "calc_parent_second_nn",
                             "combine_nn", "emb2logits", "logits2emb"):
                    weights_artifact.add_file(f"{save_dir}{name}.weights.h5")
                weights_artifact.add_file(f"{save_dir}extra_weights.npz")
                weights_artifact.add_file(f"{save_dir}arch_config.json")
                artifact_log = wandb.log_artifact(weights_artifact)
                artifact_log.wait()
                artifact = wandb.run.use_artifact(f"{save_name}:latest")
                print(f"Model saved -- artifact name: '{artifact.source_name}'")
            else:
                print(f"Model saved locally to '{save_dir}'")
        except Exception as e:
            print(f"An error occurred while saving model: {e}")

    def load_model(self, load_path):
        """Extend base load to restore pos_scale/bias and lvl_scale/bias."""
        import json as _json
        if wandb.run is not None and wandb.config.get("wandb_mode") == "online":
            artifact = wandb.use_artifact(load_path, type="model_weights")
            artifact_dir = artifact.download()
        else:
            artifact_dir = f"./artifacts/{load_path}"
        arch_cfg_path = f"{artifact_dir}/arch_config.json"
        if os.path.exists(arch_cfg_path):
            with open(arch_cfg_path) as _f:
                arch = _json.load(_f)
            self.d             = arch["embedding_size"]
            self.hidden_size   = arch["hidden_size"]
            self.layers_per_op = arch["layers_per_op"]
            self._init_networks()
        self._build_networks()
        for name, model in [
            ("ex",                    self.Ex),
            ("calc_left_nn",          self.calc_left_nn),
            ("calc_right_nn",         self.calc_right_nn),
            ("calc_parent_nn",        self.calc_parent_nn),
            ("calc_parent_second_nn", self.calc_parent_second_nn),
            ("combine_nn",            self.combine_nn),
            ("emb2logits",            self.emb2logits),
            ("logits2emb",            self.logits2emb),
        ]:
            model.load_weights(f"{artifact_dir}/{name}.weights.h5")
        extra = np.load(f"{artifact_dir}/extra_weights.npz")
        self.no_info_emb.assign(extra["no_info_emb"])
        if "pos_scale" in extra:
            self.pos_scale.assign(extra["pos_scale"])
        if "pos_bias" in extra:
            self.pos_bias.assign(extra["pos_bias"])
        if "lvl_scale" in extra:
            self.lvl_scale.assign(extra["lvl_scale"])
        if "lvl_bias" in extra:
            self.lvl_bias.assign(extra["lvl_bias"])
        print(f"Model loaded from '{load_path}' "
              f"(d={self.d}, hidden={self.hidden_size}, layers={self.layers_per_op})")


# =============================================================================
# NeuralPolarSlepianWolf_jointloss — auxiliary CE at every intermediate node
# =============================================================================

class NeuralPolarSlepianWolf_jointloss(NeuralPolarSlepianWolf):
    """
    NeuralPolarSlepianWolf with auxiliary cross-entropy supervision at every
    intermediate tree node, not just at the 2N leaf-chain positions.

    Motivation
    ----------
    In the standard training, CE is computed only at the 2N leaf decisions.
    Gradients for the MLPs at tree level ℓ must backpropagate through all
    subsequent levels — a path of length up to 2N.  At large N this causes
    severe gradient dilution and slow convergence.

    Fix
    ---
    Whenever _neural_calc_left, _neural_calc_right, or _neural_calc_parent
    produces a new embedding at an *internal* node beta (beta < N), we apply
    the shared emb2logits head to every position in that sub-block and compute
    CE against the true joint (u_j, v_j) at the corresponding leaf indices.

    This adds O(N log N) direct supervision signals.  The effective gradient
    path to any MLP is at most log2(N) steps instead of 2N.

    Implementation note
    -------------------
    The auxiliary CE tensors are accumulated into a Python list
    (self._aux_ce_terms) during the tf.function TRACE.  Because @tf.function
    unrolls Python loops at trace time, the list becomes a fixed set of
    symbolic TF tensors baked into the graph — no Python overhead at runtime.
    The GradientTape tracks through all of them normally.

    Parameters
    ----------
    aux_weight : float
        Weight of the auxiliary CE loss relative to the main leaf CE.
        Default 1.0 (equal weighting).  Reduce if the auxiliary term
        dominates early in training.
    """

    def __init__(self, source, embedding_size=32, hidden_size=64,
                 layers_per_op=2, batch=128, lr=1e-3, optimizer='adam',
                 clip_norm=1.0, aux_weight=1.0):
        super().__init__(source, embedding_size, hidden_size, layers_per_op,
                         batch, lr, optimizer, clip_norm)
        self.aux_weight = float(aux_weight)
        # Python-level state set at tf.function trace time
        self._collecting_aux  = False
        self._aux_ce_by_level = {}   # level (int) → list of scalar TF tensors
        self._u_node_targets  = {}   # node_beta (int) → (B, sz) int32 tensor
        self._v_node_targets  = {}   # butterfly-transformed targets per node
        self._N_aux           = 0     # Python int

    # ----------------------------------------------------------------
    # Per-node CE accumulation (runs at trace time inside @tf.function)
    # ----------------------------------------------------------------
    def _accum_aux_ce(self, node_beta, edge_data, training):
        """
        Apply emb2logits to every position of internal node node_beta,
        compute marginal binary CE for U and V separately, and append
        the scalar mean to self._aux_ce_by_level[level].

        Using marginal CE instead of joint 4-class CE avoids irreducible
        loss from the unknown variable during chain phases where only
        one user's decisions have been made.
        """
        level = node_beta.bit_length() - 1            # Python int at trace time
        emb   = edge_data[node_beta]                   # (B, sz, d)
        sz    = emb.shape[1]                           # static int

        logits = self.emb2logits(
            tf.reshape(emb, [-1, self.d]), training=training
        )                                              # (B*sz, 4)
        logits = tf.reshape(logits, [-1, sz, 4])       # (B, sz, 4)

        u_t = self._u_node_targets[node_beta]          # (B, sz) int32
        v_t = self._v_node_targets[node_beta]

        # Marginal U logits: P(U=0) = P(0,0)+P(0,1), P(U=1) = P(1,0)+P(1,1)
        lu0 = tf.math.reduce_logsumexp(logits[:, :, :2], axis=-1)   # (B, sz)
        lu1 = tf.math.reduce_logsumexp(logits[:, :, 2:], axis=-1)   # (B, sz)
        ce_u = tf.keras.losses.sparse_categorical_crossentropy(
            u_t, tf.stack([lu0, lu1], axis=-1), from_logits=True)    # (B, sz)

        # Marginal V logits: P(V=0) = P(0,0)+P(1,0), P(V=1) = P(0,1)+P(1,1)
        lv0 = tf.math.reduce_logsumexp(
            tf.gather(logits, [0, 2], axis=-1), axis=-1)             # (B, sz)
        lv1 = tf.math.reduce_logsumexp(
            tf.gather(logits, [1, 3], axis=-1), axis=-1)             # (B, sz)
        ce_v = tf.keras.losses.sparse_categorical_crossentropy(
            v_t, tf.stack([lv0, lv1], axis=-1), from_logits=True)    # (B, sz)

        ce = ce_u + ce_v                               # (B, sz)

        if level not in self._aux_ce_by_level:
            self._aux_ce_by_level[level] = []
        self._aux_ce_by_level[level].append(tf.reduce_mean(ce))

    # ----------------------------------------------------------------
    # Overridden calc ops — hook auxiliary CE into every internal node
    # ----------------------------------------------------------------
    def _neural_calc_left(self, beta, edge_data, training=None):
        super()._neural_calc_left(beta, edge_data, training)
        if self._collecting_aux:
            child = 2 * beta
            if child < self._N_aux:    # skip leaves — already in main loss
                # Left-child (check-node) targets: XOR of parent's two halves
                p_u = self._u_node_targets[beta]       # (B, 2l) int32
                p_v = self._v_node_targets[beta]
                l   = p_u.shape[1] // 2                # static int
                self._u_node_targets[child] = tf.math.floormod(
                    p_u[:, :l] + p_u[:, l:], 2)
                self._v_node_targets[child] = tf.math.floormod(
                    p_v[:, :l] + p_v[:, l:], 2)
                self._accum_aux_ce(child, edge_data, training)

    def _neural_calc_right(self, beta, edge_data, training=None):
        super()._neural_calc_right(beta, edge_data, training)
        if self._collecting_aux:
            child = 2 * beta + 1
            if child < self._N_aux:
                # Right-child (bit-node) targets: second half of parent (identity)
                p_u = self._u_node_targets[beta]
                p_v = self._v_node_targets[beta]
                l   = p_u.shape[1] // 2
                self._u_node_targets[child] = p_u[:, l:]
                self._v_node_targets[child] = p_v[:, l:]
                self._accum_aux_ce(child, edge_data, training)

    def _neural_calc_parent(self, beta, edge_data, training=None):
        super()._neural_calc_parent(beta, edge_data, training)
        if self._collecting_aux and beta < self._N_aux:
            # Targets for beta were set during the downward pass; reuse them.
            self._accum_aux_ce(beta, edge_data, training)

    # ----------------------------------------------------------------
    # Training step with leaf + auxiliary CE
    # ----------------------------------------------------------------
    @tf.function
    def _train_step_tf(self, u_true, v_true, N, chain_param):
        batch = u_true.shape[0]
        n     = int(round(np.log2(N)))
        chain = self._build_chain(N, chain_param)

        # Set trace-time state used by the hooked calc methods
        self._collecting_aux  = True
        self._aux_ce_by_level = {}
        self._N_aux           = N

        # Seed root targets: position k in edge_data[1] corresponds to leaf
        # br[k] (because _make_root applies bit-reversal).  Gathering u_true
        # and v_true in the same order gives exact alignment at the root.
        br_tf = tf.constant(_bit_reversal_perm(n), dtype=tf.int32)
        self._u_node_targets = {1: tf.cast(tf.gather(u_true, br_tf, axis=1), tf.int32)}
        self._v_node_targets = {1: tf.cast(tf.gather(v_true, br_tf, axis=1), tf.int32)}

        with tf.GradientTape() as tape:
            all_logits, _, _ = self._graph_pass(
                batch, N, chain, u_true, v_true, teacher=True, training=True
            )

            # Main leaf CE — marginal CE at all positions
            logits_stacked = tf.stack(all_logits, axis=1)          # (B, 2N, 4)
            u_tgts = tf.stack(
                [tf.cast(u_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)                                                         # (B,2N)
            v_tgts = tf.stack(
                [tf.cast(v_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)                                                         # (B,2N)
            lu0 = tf.math.reduce_logsumexp(logits_stacked[:, :, :2], axis=-1) # (B,2N)
            lu1 = tf.math.reduce_logsumexp(logits_stacked[:, :, 2:], axis=-1) # (B,2N)
            lv0 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [0, 2], axis=-1), axis=-1)
            lv1 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [1, 3], axis=-1), axis=-1)
            is_u_tf = tf.constant(
                [pos.user == "U" for pos in chain], dtype=tf.bool)[None, :]   # (1,2N)
            marg_logits = tf.stack([tf.where(is_u_tf, lu0, lv0),
                                    tf.where(is_u_tf, lu1, lv1)], axis=-1)    # (B,2N,2)
            marg_targets = tf.where(is_u_tf, u_tgts, v_tgts)                  # (B,2N)
            ce_leaf = tf.keras.losses.sparse_categorical_crossentropy(
                marg_targets, marg_logits, from_logits=True)                   # (B,2N)
            leaf_loss = tf.reduce_mean(tf.reduce_sum(ce_leaf, axis=1)) / float(N)

            # Auxiliary CE — averaged across levels to keep scale comparable
            # to leaf_loss (which is normalised by N).
            if self._aux_ce_by_level:
                level_means = [tf.reduce_mean(tf.stack(terms))
                               for terms in self._aux_ce_by_level.values()]
                aux_loss = tf.add_n(level_means) / float(len(level_means))
            else:
                aux_loss = tf.zeros((), dtype=_DTYPE)

            loss = leaf_loss + self.aux_weight * aux_loss

        self._collecting_aux = False

        grads = tape.gradient(loss, self.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, self.clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return leaf_loss   # leaf loss only — consistent metric with parent class


# =============================================================================
# NeuralPolarSlepianWolf_jointloss_positional — joint-loss + level encoding
# =============================================================================

class NeuralPolarSlepianWolf_jointloss_positional(
        NeuralPolarSlepianWolf_jointloss,
        NeuralPolarSlepianWolf_positional):
    """
    Combines NeuralPolarSlepianWolf_jointloss and NeuralPolarSlepianWolf_positional.

    MRO: jointloss_positional → jointloss → positional → NeuralPolarSlepianWolf

    How the two contributions interact via Python MRO
    --------------------------------------------------
    _neural_calc_left / _neural_calc_right / _neural_calc_parent:
        The jointloss override calls super(), which resolves to the positional
        override.  The positional version injects the sinusoidal level embedding
        into the inputs and updates edge_data.  Control returns to jointloss,
        which propagates butterfly-transformed targets and accumulates the
        auxiliary CE term.

    Everything else (_make_root, _get_level_emb, pos/lvl_scale/bias variables,
    _train_step_tf, _accum_aux_ce) is resolved cleanly through the MRO with
    no extra code required here.

    Parameters
    ----------
    aux_weight : float
        Weight of the level-normalised auxiliary CE loss (default 1.0).
    """

    def __init__(self, source, embedding_size=32, hidden_size=64,
                 layers_per_op=2, batch=128, lr=1e-3, optimizer='adam',
                 clip_norm=1.0, aux_weight=1.0):
        # MRO chain for __init__:
        #   jointloss.__init__  → adds aux_weight / _collecting_aux / etc.
        #   positional.__init__ → adds pos_scale / pos_bias / lvl_scale / lvl_bias
        #   base.__init__       → builds networks
        super().__init__(source, embedding_size, hidden_size, layers_per_op,
                         batch, lr, optimizer, clip_norm, aux_weight=aux_weight)

    def save_model(self, save_name):
        """Save weights (via positional.save_model) and fix class name in JSON."""
        super().save_model(save_name)
        try:
            import json as _json
            save_dir = (f"./artifacts/tmp/{wandb.run.name}/"
                        if wandb.run is not None
                        else f"./artifacts/tmp/{save_name}/")
            cfg_path = f"{save_dir}arch_config.json"
            if os.path.exists(cfg_path):
                with open(cfg_path) as _f:
                    cfg = _json.load(_f)
                cfg["class"] = "NeuralPolarSlepianWolf_jointloss_positional"
                with open(cfg_path, "w") as _f:
                    _json.dump(cfg, _f)
        except Exception:
            pass


# =============================================================================
# NeuralPolarSlepianWolf_jointloss_hard — hard-masked aux CE at internal nodes
# =============================================================================

class NeuralPolarSlepianWolf_jointloss_hard(NeuralPolarSlepianWolf_jointloss):
    """
    Extends NeuralPolarSlepianWolf_jointloss with hard masking at internal nodes.

    At each internal node during the auxiliary CE computation, we track which
    positions have U fully determined (all U-leaf descendants decided) and/or V
    fully determined.  The 4-class logits are then hard-masked:

      - u known, v unknown → mask wrong u-row to -inf, CE on v only
      - v known, u unknown → mask wrong v-column to -inf, CE on u only
      - both known         → skip (zero loss)
      - neither known      → marginal CE_u + CE_v (same as parent class)

    This removes the need for the network to learn deterministic XOR
    relationships — the structure is enforced analytically — and focuses all
    gradient signal on the genuinely uncertain predictions.

    Knowability masks are Python-level booleans, resolved at @tf.function trace
    time (the chain loop is unrolled), so there is zero runtime overhead.
    """

    def __init__(self, source, embedding_size=32, hidden_size=64,
                 layers_per_op=2, batch=128, lr=1e-3, optimizer='adam',
                 clip_norm=1.0, aux_weight=1.0):
        super().__init__(source, embedding_size, hidden_size, layers_per_op,
                         batch, lr, optimizer, clip_norm, aux_weight=aux_weight)
        # Per-node knowability masks: node_beta → list[bool] of length sz
        # Populated during @tf.function trace alongside _u_node_targets.
        self._u_node_known = {}   # True if ALL U-leaf descendants decided
        self._v_node_known = {}   # True if ALL V-leaf descendants decided

    # ----------------------------------------------------------------
    # Override calc hooks to propagate knowability masks
    # ----------------------------------------------------------------
    def _neural_calc_left(self, beta, edge_data, training=None):
        # Call grandparent (base class) calc_left, then jointloss target propagation
        super()._neural_calc_left(beta, edge_data, training)
        # Propagate knowability masks for the left child (check node)
        if self._collecting_aux:
            child = 2 * beta
            if child < self._N_aux and beta in self._u_node_known:
                p_uk = self._u_node_known[beta]   # list[bool], length 2l
                p_vk = self._v_node_known[beta]
                l = len(p_uk) // 2
                # Check node: XOR of first and second halves.
                # Known iff BOTH halves known.
                self._u_node_known[child] = [
                    p_uk[k] and p_uk[k + l] for k in range(l)]
                self._v_node_known[child] = [
                    p_vk[k] and p_vk[k + l] for k in range(l)]

    def _neural_calc_right(self, beta, edge_data, training=None):
        super()._neural_calc_right(beta, edge_data, training)
        if self._collecting_aux:
            child = 2 * beta + 1
            if child < self._N_aux and beta in self._u_node_known:
                p_uk = self._u_node_known[beta]
                p_vk = self._v_node_known[beta]
                l = len(p_uk) // 2
                # Bit node: second half of parent (identity mapping).
                self._u_node_known[child] = [p_uk[k + l] for k in range(l)]
                self._v_node_known[child] = [p_vk[k + l] for k in range(l)]

    def _neural_calc_parent(self, beta, edge_data, training=None):
        super()._neural_calc_parent(beta, edge_data, training)
        # After calc_parent, update beta's knowability from children.
        if self._collecting_aux and beta < self._N_aux:
            lc = 2 * beta
            rc = 2 * beta + 1
            if lc in self._u_node_known and rc in self._u_node_known:
                # First half = left child (XOR), second half = right child
                self._u_node_known[beta] = (
                    self._u_node_known[lc] + self._u_node_known[rc])
                self._v_node_known[beta] = (
                    self._v_node_known[lc] + self._v_node_known[rc])

    # ----------------------------------------------------------------
    # Hard-masked auxiliary CE
    # ----------------------------------------------------------------
    def _accum_aux_ce(self, node_beta, edge_data, training):
        """
        Apply emb2logits to every position of internal node node_beta.
        Hard-mask the logits based on knowability, then compute CE only
        on the uncertain dimensions.
        """
        level = node_beta.bit_length() - 1
        emb   = edge_data[node_beta]                    # (B, sz, d)
        sz    = emb.shape[1]                             # static int

        logits = self.emb2logits(
            tf.reshape(emb, [-1, self.d]), training=training)
        logits = tf.reshape(logits, [-1, sz, 4])         # (B, sz, 4)

        u_t = self._u_node_targets[node_beta]            # (B, sz) int32
        v_t = self._v_node_targets[node_beta]

        # Get knowability masks (Python lists of bools, length sz)
        u_known = self._u_node_known.get(node_beta, [False] * sz)
        v_known = self._v_node_known.get(node_beta, [False] * sz)

        # Classify positions at trace time (Python booleans)
        both_known_pos  = [u_known[k] and v_known[k] for k in range(sz)]
        u_only_pos      = [u_known[k] and not v_known[k] for k in range(sz)]
        v_only_pos      = [not u_known[k] and v_known[k] for k in range(sz)]
        neither_pos     = [not u_known[k] and not v_known[k] for k in range(sz)]

        # Skip if ALL positions are both-known (nothing to learn)
        if all(both_known_pos):
            return

        ce_terms = []

        # --- Positions where U is known, V unknown: CE on V only ---
        u_only_idx = [k for k in range(sz) if u_only_pos[k]]
        if u_only_idx:
            idx_tf = tf.constant(u_only_idx, dtype=tf.int32)
            lg = tf.gather(logits, idx_tf, axis=1)        # (B, n_u, 4)
            ut = tf.gather(u_t, idx_tf, axis=1)           # (B, n_u) — known u vals
            vt = tf.gather(v_t, idx_tf, axis=1)           # (B, n_u) — v targets

            # Hard mask: for each sample, zero out the wrong u-row.
            # If u=0: keep logits 0,1 (u=0,v=0/1), mask logits 2,3
            # If u=1: keep logits 2,3 (u=1,v=0/1), mask logits 0,1
            # Build mask: (B, n_u, 4)
            ut_exp = tf.cast(ut, _DTYPE)[:, :, tf.newaxis]      # (B, n_u, 1)
            # row_match[b,k,c] = 1 if class c's u-component == ut[b,k]
            class_u = tf.constant([0.0, 0.0, 1.0, 1.0], dtype=_DTYPE)  # (4,)
            row_match = tf.cast(
                tf.equal(class_u[tf.newaxis, tf.newaxis, :], ut_exp),
                _DTYPE)                                          # (B, n_u, 4)
            lg_masked = lg + (1.0 - row_match) * (-1e9)         # -inf on wrong row

            # Conditional V logits within the correct row
            # For u=0: active logits at indices 0,1 → V=0 and V=1
            # For u=1: active logits at indices 2,3 → V=0 and V=1
            # Extract them: logits[2*u] and logits[2*u+1]
            base = tf.cast(ut * 2, tf.int32)                    # (B, n_u)
            # Gather the two V-logits per position
            b_idx = tf.repeat(
                tf.range(tf.shape(lg)[0])[:, tf.newaxis],
                tf.shape(lg)[1], axis=1)                         # (B, n_u)
            k_idx = tf.tile(
                tf.range(tf.shape(lg)[1])[tf.newaxis, :],
                [tf.shape(lg)[0], 1])                            # (B, n_u)
            lv0 = tf.gather_nd(lg, tf.stack(
                [b_idx, k_idx, base], axis=-1))                  # (B, n_u)
            lv1 = tf.gather_nd(lg, tf.stack(
                [b_idx, k_idx, base + 1], axis=-1))              # (B, n_u)
            v_logits = tf.stack([lv0, lv1], axis=-1)             # (B, n_u, 2)

            ce_v = tf.keras.losses.sparse_categorical_crossentropy(
                vt, v_logits, from_logits=True)                  # (B, n_u)
            ce_terms.append(tf.reduce_mean(ce_v))

        # --- Positions where V is known, U unknown: CE on U only ---
        v_only_idx = [k for k in range(sz) if v_only_pos[k]]
        if v_only_idx:
            idx_tf = tf.constant(v_only_idx, dtype=tf.int32)
            lg = tf.gather(logits, idx_tf, axis=1)        # (B, n_v, 4)
            ut = tf.gather(u_t, idx_tf, axis=1)           # (B, n_v) — u targets
            vt = tf.gather(v_t, idx_tf, axis=1)           # (B, n_v) — known v vals

            # Extract conditional U logits given known v.
            # Logit layout: 0=(u0,v0), 1=(u0,v1), 2=(u1,v0), 3=(u1,v1)
            # If v=0: active classes are 0 and 2 → U=0 and U=1
            # If v=1: active classes are 1 and 3 → U=0 and U=1
            b_idx = tf.repeat(
                tf.range(tf.shape(lg)[0])[:, tf.newaxis],
                tf.shape(lg)[1], axis=1)
            k_idx = tf.tile(
                tf.range(tf.shape(lg)[1])[tf.newaxis, :],
                [tf.shape(lg)[0], 1])
            vt_int = tf.cast(vt, tf.int32)
            # U=0 logit index: v_val (0 or 1), U=1 logit index: v_val + 2
            lu0 = tf.gather_nd(lg, tf.stack(
                [b_idx, k_idx, vt_int], axis=-1))                # (B, n_v)
            lu1 = tf.gather_nd(lg, tf.stack(
                [b_idx, k_idx, vt_int + 2], axis=-1))            # (B, n_v)
            u_logits = tf.stack([lu0, lu1], axis=-1)             # (B, n_v, 2)

            ce_u = tf.keras.losses.sparse_categorical_crossentropy(
                ut, u_logits, from_logits=True)                  # (B, n_v)
            ce_terms.append(tf.reduce_mean(ce_u))

        # --- Positions where neither is known: marginal CE_u + CE_v ---
        neither_idx = [k for k in range(sz) if neither_pos[k]]
        if neither_idx:
            idx_tf = tf.constant(neither_idx, dtype=tf.int32)
            lg = tf.gather(logits, idx_tf, axis=1)
            ut_n = tf.gather(u_t, idx_tf, axis=1)
            vt_n = tf.gather(v_t, idx_tf, axis=1)

            lu0 = tf.math.reduce_logsumexp(lg[:, :, :2], axis=-1)
            lu1 = tf.math.reduce_logsumexp(lg[:, :, 2:], axis=-1)
            ce_u = tf.keras.losses.sparse_categorical_crossentropy(
                ut_n, tf.stack([lu0, lu1], axis=-1), from_logits=True)

            lv0 = tf.math.reduce_logsumexp(
                tf.gather(lg, [0, 2], axis=-1), axis=-1)
            lv1 = tf.math.reduce_logsumexp(
                tf.gather(lg, [1, 3], axis=-1), axis=-1)
            ce_v = tf.keras.losses.sparse_categorical_crossentropy(
                vt_n, tf.stack([lv0, lv1], axis=-1), from_logits=True)

            ce_terms.append(tf.reduce_mean(ce_u + ce_v))

        # (both_known positions contribute nothing)

        if ce_terms:
            if level not in self._aux_ce_by_level:
                self._aux_ce_by_level[level] = []
            self._aux_ce_by_level[level].append(
                tf.add_n(ce_terms) / float(len(ce_terms)))

    # ----------------------------------------------------------------
    # Training step — initialise knowability masks at the root
    # ----------------------------------------------------------------
    @tf.function
    def _train_step_tf(self, u_true, v_true, N, chain_param):
        batch = u_true.shape[0]
        n     = int(round(np.log2(N)))
        chain = self._build_chain(N, chain_param)

        # Set trace-time state
        self._collecting_aux  = True
        self._aux_ce_by_level = {}
        self._N_aux           = N

        # Seed root targets (same as parent class)
        br_tf = tf.constant(_bit_reversal_perm(n), dtype=tf.int32)
        br    = _bit_reversal_perm(n)  # Python list for mask indexing
        self._u_node_targets = {
            1: tf.cast(tf.gather(u_true, br_tf, axis=1), tf.int32)}
        self._v_node_targets = {
            1: tf.cast(tf.gather(v_true, br_tf, axis=1), tf.int32)}

        # Track which leaves have been decided (Python sets, trace-time).
        # Updated after each chain step; used to rebuild root masks.
        self._u_decided = set()
        self._v_decided = set()

        # Initialize root knowability: root position k (after bit-reversal)
        # corresponds to leaf br[k].  No decisions yet → all False.
        self._u_node_known = {1: [False] * N}
        self._v_node_known = {1: [False] * N}

        with tf.GradientTape() as tape:
            # Custom graph pass that updates root masks before each step
            edge_data = self._init_edge_data(batch, N, training=True)
            dec_head  = 1
            all_logits = []
            leaf_first_user = {}
            _class_u = tf.constant([0, 0, 1, 1], dtype=tf.int32)
            _class_v = tf.constant([0, 1, 0, 1], dtype=tf.int32)

            for step_idx, pos in enumerate(chain):
                j     = pos.index
                is_u  = (pos.user == "U")
                leaf_edge  = j + N
                target_vtx = leaf_edge >> 1

                # UPDATE root knowability mask before this step's tree navigation.
                # Root position k corresponds to leaf br[k].
                self._u_node_known[1] = [
                    br[k] in self._u_decided for k in range(N)]
                self._v_node_known[1] = [
                    br[k] in self._v_decided for k in range(N)]

                dec_head = self._step_to(
                    dec_head, target_vtx, edge_data, training=True)

                temp     = edge_data[leaf_edge][:, 0, :]
                if leaf_edge & 1 == 0:
                    self._neural_calc_left(target_vtx, edge_data, training=True)
                else:
                    self._neural_calc_right(target_vtx, edge_data, training=True)
                top_down = edge_data[leaf_edge][:, 0, :]
                combined = self.combine_nn(
                    tf.concat([top_down, temp], axis=-1), training=True)
                logits   = self.emb2logits(combined, training=True)
                all_logits.append(logits)

                # Teacher forcing: store leaf embedding
                u_j = tf.cast(u_true[:, j], tf.int32)
                v_j = tf.cast(v_true[:, j], tf.int32)
                if j not in leaf_first_user:
                    leaf_first_user[j] = pos.user
                    if is_u:
                        valid   = tf.equal(_class_u, tf.reshape(u_j, [-1, 1]))
                        lp_part = tf.where(valid,
                                           tf.constant(_LOG_HALF, dtype=_DTYPE),
                                           tf.constant(-30.0,     dtype=_DTYPE))
                    else:
                        valid   = tf.equal(_class_v, tf.reshape(v_j, [-1, 1]))
                        lp_part = tf.where(valid,
                                           tf.constant(_LOG_HALF, dtype=_DTYPE),
                                           tf.constant(-30.0,     dtype=_DTYPE))
                    new_emb = self.logits2emb(lp_part, training=True)
                else:
                    s   = u_j * 2 + v_j
                    lp  = tf.one_hot(s, 4, on_value=0.0,
                                     off_value=-30.0, dtype=_DTYPE)
                    new_emb = self.logits2emb(lp, training=True)
                edge_data[leaf_edge] = new_emb[:, tf.newaxis, :]

                # Mark this leaf as decided (Python trace-time)
                if is_u:
                    self._u_decided.add(j)
                else:
                    self._v_decided.add(j)

            # ---------- Leaf loss (marginal CE at all positions) ----------
            logits_stacked = tf.stack(all_logits, axis=1)       # (B, 2N, 4)
            u_tgts = tf.stack(
                [tf.cast(u_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)
            v_tgts = tf.stack(
                [tf.cast(v_true[:, pos.index], tf.int32) for pos in chain],
                axis=1)
            lu0 = tf.math.reduce_logsumexp(logits_stacked[:, :, :2], axis=-1)
            lu1 = tf.math.reduce_logsumexp(logits_stacked[:, :, 2:], axis=-1)
            lv0 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [0, 2], axis=-1), axis=-1)
            lv1 = tf.math.reduce_logsumexp(
                tf.gather(logits_stacked, [1, 3], axis=-1), axis=-1)
            is_u_tf = tf.constant(
                [pos.user == "U" for pos in chain], dtype=tf.bool)[None, :]
            marg_logits = tf.stack([tf.where(is_u_tf, lu0, lv0),
                                    tf.where(is_u_tf, lu1, lv1)], axis=-1)
            marg_targets = tf.where(is_u_tf, u_tgts, v_tgts)
            ce_leaf = tf.keras.losses.sparse_categorical_crossentropy(
                marg_targets, marg_logits, from_logits=True)
            leaf_loss = tf.reduce_mean(tf.reduce_sum(ce_leaf, axis=1)) / float(N)

            # ---------- Auxiliary loss ----------
            if self._aux_ce_by_level:
                level_means = [tf.reduce_mean(tf.stack(terms))
                               for terms in self._aux_ce_by_level.values()]
                aux_loss = tf.add_n(level_means) / float(len(level_means))
            else:
                aux_loss = tf.zeros((), dtype=_DTYPE)

            loss = leaf_loss + self.aux_weight * aux_loss

        self._collecting_aux = False

        grads = tape.gradient(loss, self.trainable_variables)
        grads, _ = tf.clip_by_global_norm(grads, self.clip_norm)
        self.optimizer.apply_gradients(zip(grads, self.trainable_variables))
        return leaf_loss
