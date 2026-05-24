import binascii
import math
from dataclasses import dataclass
from time import time
from typing import Dict, List, Optional, Tuple
from models.layers import SplitEvenOdd, Interleave, F2, Fq, MeanTensor
import numpy as np
import tensorflow as tf
from tensorflow.keras import Model
import wandb


def _h_inv(h: float) -> float:
    """
    Inverse binary entropy: returns p in [0, 0.5] such that H_b(p) = h.

    Used to convert a synthetic-channel entropy H(U_j | past) into the
    MAP error probability at that position, giving a union-bound on FER:

        FER ≤ Σ_{j frozen} h^{-1}(H(U_j | past))
    """
    if h <= 0.0:
        return 0.0
    if h >= 1.0:
        return 0.5
    lo, hi = 0.0, 0.5
    for _ in range(64):          # 64 bisection steps → ~1e-19 precision
        mid = (lo + hi) * 0.5
        hm  = -mid * np.log2(mid) - (1.0 - mid) * np.log2(1.0 - mid)
        if hm < h:
            lo = mid
        else:
            hi = mid
    return (lo + hi) * 0.5


# =============================================================================
# Adapted analytical core for the two-user monotone-chain decoder
# -----------------------------------------------------------------------------
# This file intentionally mirrors the main analytical components used in
# eitanspi/polar-codes-mac (decoder_interleaved.py), but is adapted from the
# MAC setting to the two-user Slepian-Wolf source-coding setting requested by
# the user:
#   - the root edge is initialized from the joint source prior P_{XY}
#     instead of a MAC channel posterior P(X,Y | Z)
#   - the supported path is the structured monotone chain
#         U^i -> V^N -> U_{i+1}^N
#   - the design phase estimates synthetic conditional entropies for source
#     coding using genie-aided SC decisions
#
# The tensor equations and computational-graph navigation (calcLeft,
# calcRight, calcParent, stepTo) follow the Ren et al. style used in the repo,
# and not the single-user LLR formulas from ordinary source coding.
# =============================================================================

_NEG_INF = -np.inf
_LOG_HALF = np.log(0.5)
_LOG_QUARTER = np.log(0.25)


def _logsumexp4(a, b, c, d):
    return np.logaddexp(np.logaddexp(a, b), np.logaddexp(c, d))


# -----------------------------------------------------------------------------
# 2x2 tensor operations in the log domain
# These are the same main analytical components used in the MAC repo.
# -----------------------------------------------------------------------------
def _circ_conv_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Vectorized circular convolution ⊛ for arrays of shape (L, 2, 2).

    This is the binary specialization of the tensor convolution in the paper.
    For pair-valued variables over Z2 x Z2:
        out[a,b] = logsum_{a',b'} A[a^a', b^b'] + B[a', b'].
    """
    A00 = A[:, 0, 0]
    A01 = A[:, 0, 1]
    A10 = A[:, 1, 0]
    A11 = A[:, 1, 1]
    B00 = B[:, 0, 0]
    B01 = B[:, 0, 1]
    B10 = B[:, 1, 0]
    B11 = B[:, 1, 1]

    out = np.empty_like(A)
    out[:, 0, 0] = np.logaddexp(
        np.logaddexp(A00 + B00, A01 + B01),
        np.logaddexp(A10 + B10, A11 + B11),
    )
    out[:, 0, 1] = np.logaddexp(
        np.logaddexp(A01 + B00, A00 + B01),
        np.logaddexp(A11 + B10, A10 + B11),
    )
    out[:, 1, 0] = np.logaddexp(
        np.logaddexp(A10 + B00, A11 + B01),
        np.logaddexp(A00 + B10, A01 + B11),
    )
    out[:, 1, 1] = np.logaddexp(
        np.logaddexp(A11 + B00, A10 + B01),
        np.logaddexp(A01 + B10, A00 + B11),
    )
    return out


def _norm_prod_batch(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """
    Vectorized normalized elementwise product ⊙ for arrays of shape (L, 2, 2).
    """
    raw = A + B
    total = np.logaddexp(
        np.logaddexp(raw[:, 0, 0], raw[:, 0, 1]),
        np.logaddexp(raw[:, 1, 0], raw[:, 1, 1]),
    )
    finite = np.isfinite(total)
    result = raw.copy()
    result[finite] -= total[finite, None, None]
    return result


def _norm_prod_single(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    raw = A + B
    total = np.logaddexp(
        np.logaddexp(raw[0, 0], raw[0, 1]),
        np.logaddexp(raw[1, 0], raw[1, 1]),
    )
    if np.isfinite(total):
        return raw - total
    return raw.copy()


def _normalize_tensor_single(T: np.ndarray) -> np.ndarray:
    total = np.logaddexp(
        np.logaddexp(T[0, 0], T[0, 1]),
        np.logaddexp(T[1, 0], T[1, 1]),
    )
    if np.isfinite(total):
        return T - total
    return T.copy()


# -----------------------------------------------------------------------------
# Polar helpers
# -----------------------------------------------------------------------------
def _bit_reversal_perm(n: int) -> np.ndarray:
    N = 1 << n
    perm = np.zeros(N, dtype=np.int64)
    for i in range(N):
        b = f"{i:0{n}b}"[::-1]
        perm[i] = int(b, 2)
    return perm


def _polar_transform_batch(vecs: np.ndarray) -> np.ndarray:
    """
    Arikan transform over GF(2) for a batch of vectors.

    We keep the same recursive butterfly convention used by the existing code:
    the transform is its own inverse over GF(2).
    """
    out = vecs.copy().astype(np.int8)
    N = out.shape[1]
    step = 1
    while step < N:
        block = step * 2
        for start in range(0, N, block):
            out[:, start:start + step] ^= out[:, start + step:start + block]
        step *= 2
    return out


# -----------------------------------------------------------------------------
# Computational graph
# This is the repo's main component, adapted to source initialization.
# -----------------------------------------------------------------------------
class _CompGraphSW:
    """
    Computational graph for SC decoding of two-user Slepian-Wolf polar codes.

    Indexing matches the MAC repo decoder_interleaved.py:
      - edge 1 is the root; edges N..2N-1 are leaves
      - vertex beta owns parent edge beta and child edges 2beta, 2beta+1

    Every edge stores an array of 2x2 log-probability tensors.  The crucial
    distinction from single-user source coding is that each tensor is a *joint*
    belief over the current pair-valued variable (U_j, V_j), not a scalar LLR.
    """

    def __init__(self, n: int, log_root_pair: np.ndarray):
        self.n = n
        self.N = 1 << n
        N = self.N

        self.edge_data: List[Optional[np.ndarray]] = [None] * (2 * N)

        # Same main component as in the MAC repo: the root is bit-reversed so
        # that leaf pairing aligns with the standard polar butterfly recursion.
        br = _bit_reversal_perm(n)
        root = log_root_pair[br].copy()  # shape (N, 2, 2)
        totals = np.logaddexp(
            np.logaddexp(root[:, 0, 0], root[:, 0, 1]),
            np.logaddexp(root[:, 1, 0], root[:, 1, 1]),
        )
        finite = np.isfinite(totals)
        root[finite] -= totals[finite, None, None]
        self.edge_data[1] = root

        for beta in range(2, 2 * N):
            level = beta.bit_length() - 1
            size = N >> level
            self.edge_data[beta] = np.full((size, 2, 2), _LOG_QUARTER, dtype=np.float64)

        self.dec_head = 1

    def calc_left(self, beta: int) -> None:
        """eq. (13): left = circ_conv(parent[:l], norm_prod(parent[l:], right))."""
        parent = self.edge_data[beta]
        right = self.edge_data[2 * beta + 1]
        l = right.shape[0]
        temp = _norm_prod_batch(parent[l:], right)
        self.edge_data[2 * beta] = _circ_conv_batch(parent[:l], temp)

    def calc_right(self, beta: int) -> None:
        """eq. (14) specialized to the binary/XOR case."""
        parent = self.edge_data[beta]
        left = self.edge_data[2 * beta]
        l = left.shape[0]
        temp = _circ_conv_batch(left, parent[:l])
        self.edge_data[2 * beta + 1] = _norm_prod_batch(parent[l:], temp)

    def calc_parent(self, beta: int) -> None:
        """eq. (15): parent[:l] = circ_conv(left, right), parent[l:] = right."""
        left = self.edge_data[2 * beta]
        right = self.edge_data[2 * beta + 1]
        l = left.shape[0]
        parent = np.empty((2 * l, 2, 2), dtype=np.float64)
        parent[:l] = _circ_conv_batch(left, right)
        parent[l:] = right
        self.edge_data[beta] = parent

    def _get_path(self, current: int, target: int) -> List[int]:
        if current == target:
            return []
        path_up: List[int] = []
        path_down: List[int] = []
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
        path = self._get_path(self.dec_head, target)
        for beta in path:
            self._step_one(beta)
        self.dec_head = target


@dataclass
class _ChainPosition:
    user: str  # 'U' or 'V'
    index: int  # 0-based in that user's polar vector


class PolarCodeSlepianWolf(Model):
    """
    Analytical two-user Slepian-Wolf polar code for the structured monotone chain

        U^i -> V^N -> U_{i+1}^N.

    The implementation follows the main analytical components used in the MAC
    repo's interleaved decoder, but adapts them to source coding:
      - root initialization uses the joint source prior P_{XY}
      - leaf decisions marginalize the joint tensor to either U_j or V_j
      - design uses synthetic conditional entropies, not channel reliabilities

    Supported scope
    ---------------
    Binary memoryless sources only (qx=qy=2), which matches the provided
    memoryless_sw class and the 2x2 tensor algebra used by the referenced MAC
    code and the uploaded paper.
    """

    def __init__(self, source, batch=100, config=None, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.source = source
        self.batch = int(batch)
        self.config = config or {}
        self.split_even_odd = SplitEvenOdd(axis=1)
        self.f2 = F2()
        if int(source.qx) != 2 or int(source.qy) != 2:
            raise NotImplementedError(
                "PolarCodeSlepianWolf currently supports only binary joint sources."
            )

        joint = np.array(source.joint_distribution.numpy(), dtype=np.float64)
        joint = np.clip(joint / joint.sum(), 1e-15, 1.0)
        self.log_joint = np.log(joint)

        # Keras Model already owns the property "dtype"
        self.tf_dtype = tf.float32

    # ------------------------------------------------------------------
    # Basic structure helpers
    # ------------------------------------------------------------------
    @staticmethod
    def transform(u, N):
        u = np.asarray(u)
        squeeze_back = False
        if u.ndim == 1:
            u = u[np.newaxis, :]
            squeeze_back = True
        out = _polar_transform_batch(u)
        return out[0] if squeeze_back else out

    def transform2(self, u, N):
        if N == 1:
            return u
        else:
            # R_N maps odd/even indices (i.e., u1u2/u2) to first/second half
            # Compute odd/even outputs of (I_{N/2} \otimes G_2) transform
            u_odd, u_even = self.split_even_odd.call(u)
            x_left = self.transform2(self.f2.mod(u_odd, u_even), N//2)
            x_right = self.transform2(u_even, N//2)
            return tf.concat([x_left, x_right], axis=1)

    @staticmethod
    def transform_inv(u, N):
        # G_N^{-1} = G_N over GF(2)
        u = np.asarray(u)
        squeeze_back = False
        if u.ndim == 1:
            u = u[np.newaxis, :]
            squeeze_back = True
        out = _polar_transform_batch(u)
        return out[0] if squeeze_back else out

    @staticmethod
    def _build_chain(N, chain_param):
        i = N // 2 if chain_param is None else int(round(float(chain_param) * N))
        if not (0 <= i <= N):
            raise ValueError(f"chain_param must be in [0, {N}] for N={N}")
        chain = []
        for j in range(i):
            chain.append(_ChainPosition("U", j))
        for j in range(N):
            chain.append(_ChainPosition("V", j))
        for j in range(i, N):
            chain.append(_ChainPosition("U", j))
        return chain

    def _root_prior(self, N):
        """
        Memoryless source initialization.

        Unlike the MAC repo, where the root comes from P(X,Y|Z_j), here every
        position starts from the same joint source prior P_{XY}. The root edge
        therefore stores N identical 2x2 log-probability tensors.
        """
        return np.broadcast_to(self.log_joint, (N, 2, 2)).copy()

    @staticmethod
    def _leaf_tensor(u_val, v_val):
        """
        Partially deterministic leaf tensor used after each SC decision.

        This is the source-coding analogue of the partial-decision update in the
        monotone-chain paper / MAC repo:
          - none known      -> uniform over the 4 joint states
          - only U known    -> uniform over the 2 states compatible with U
          - only V known    -> uniform over the 2 states compatible with V
          - both known      -> deterministic atom
        """
        T = np.full((2, 2), _NEG_INF, dtype=np.float64)
        if u_val is None and v_val is None:
            T[:, :] = _LOG_QUARTER
        elif u_val is not None and v_val is None:
            T[int(u_val), 0] = _LOG_HALF
            T[int(u_val), 1] = _LOG_HALF
        elif u_val is None and v_val is not None:
            T[0, int(v_val)] = _LOG_HALF
            T[1, int(v_val)] = _LOG_HALF
        else:
            T[int(u_val), int(v_val)] = 0.0
        return T

    @staticmethod
    def _marginalize(post, user):
        if user == "U":
            log0 = np.logaddexp(post[:, 0, 0], post[:, 0, 1])
            log1 = np.logaddexp(post[:, 1, 0], post[:, 1, 1])
        else:
            log0 = np.logaddexp(post[:, 0, 0], post[:, 1, 0])
            log1 = np.logaddexp(post[:, 0, 1], post[:, 1, 1])
        total = np.logaddexp(log0, log1)
        return np.stack([log0 - total, log1 - total], axis=1)

    @staticmethod
    def _binary_entropy_from_log_marg(log_marg):
        p0 = np.exp(log_marg[:, 0])
        p1 = np.exp(log_marg[:, 1])
        p0 = np.clip(p0, 1e-12, 1.0)
        p1 = np.clip(p1, 1e-12, 1.0)
        return -(p0 * np.log2(p0) + p1 * np.log2(p1))

    @staticmethod
    def _hard_decide(log_marg):
        return (log_marg[:, 1] > log_marg[:, 0]).astype(np.int8)

    # ------------------------------------------------------------------
    # Encoder
    # ------------------------------------------------------------------
    def encode(self, x, y, N):
        """
        Encoder X: U^N = X^N G_N
        Encoder Y: V^N = Y^N G_N
        """
        u = self.transform(x.astype(np.int8), N)
        v = self.transform(y.astype(np.int8), N)
        return u, v

    # ------------------------------------------------------------------
    # Single-block SC decoder
    # ------------------------------------------------------------------
    def _decode_single(self, u_true, v_true, tx_u, tx_v, chain_param, use_true_past):
        """
        SC decode one block using the structured merged order.

        tx_u, tx_v are boolean masks indicating transmitted symbols from each
        encoder. At a transmitted leaf the decoder uses the actual value; at an
        untransmitted leaf it performs an SC decision based on the marginalized
        joint posterior.
        """
        N = int(u_true.shape[0])
        n = int(round(math.log2(N)))
        chain = self._build_chain(N, chain_param) # structured monotone chain of positions to decode

        graph = _CompGraphSW(n=n, log_root_pair=self._root_prior(N))
        u_hat = np.full(N, -1, dtype=np.int8)
        v_hat = np.full(N, -1, dtype=np.int8)
        ent_u = np.zeros(N, dtype=np.float64)
        ent_v = np.zeros(N, dtype=np.float64)

        # Initialize all leaves to fully unknown.
        for j in range(N):
            graph.edge_data[N + j][0] = self._leaf_tensor(None, None)

        i_u = 0
        i_v = 0

        for pos in chain:
            gamma = 0 if pos.user == "U" else 1
            if gamma == 0:
                i_u += 1
                leaf_idx0 = pos.index
                is_transmitted = bool(tx_u[leaf_idx0])
            else:
                i_v += 1
                leaf_idx0 = pos.index
                is_transmitted = bool(tx_v[leaf_idx0])

            leaf_edge = leaf_idx0 + N
            target_vertex = leaf_edge >> 1
            graph.step_to(target_vertex)

            # Same leaf-update pattern as the MAC repo.
            temp = graph.edge_data[leaf_edge][0].copy()
            if leaf_edge & 1 == 0:
                graph.calc_left(target_vertex)
            else:
                graph.calc_right(target_vertex)
            top_down = graph.edge_data[leaf_edge][0]
            combined = _norm_prod_single(top_down, temp) #
            # combined = _normalize_tensor_single(combined) # Redundant as we already normalized

            # Leaf processing:
            # start from the joint posterior over (U_j, V_j), then marginalize.
            log_marg = self._marginalize(combined[None, ...], pos.user)
            entropy = self._binary_entropy_from_log_marg(log_marg)[0]

            if pos.user == "U":
                ent_u[leaf_idx0] = entropy
                if is_transmitted or use_true_past:
                    bit = int(u_true[leaf_idx0])
                else:
                    bit = int(self._hard_decide(log_marg)[0])
                u_hat[leaf_idx0] = bit
            else:
                ent_v[leaf_idx0] = entropy
                if is_transmitted or use_true_past:
                    bit = int(v_true[leaf_idx0])
                else:
                    bit = int(self._hard_decide(log_marg)[0])
                v_hat[leaf_idx0] = bit

            # Update the leaf with a partially deterministic tensor.
            u_val = None if u_hat[leaf_idx0] < 0 else int(u_hat[leaf_idx0])
            v_val = None if v_hat[leaf_idx0] < 0 else int(v_hat[leaf_idx0])
            graph.edge_data[leaf_edge][0] = self._leaf_tensor(u_val, v_val)

        x_hat = self.transform_inv(u_hat, N)
        y_hat = self.transform_inv(v_hat, N)
        return {
            "u_hat": u_hat,
            "v_hat": v_hat,
            "x_hat": x_hat,
            "y_hat": y_hat,
            "Hu": ent_u,
            "Hv": ent_v,
        }

    def decode_block_batch(self, u_true, v_true, Ax, Ay, chain_param, use_true_past=False):
        """
        Batch wrapper around the SC decoder.

        Ax, Ay are the transmitted-index sets selected by the design procedure.
        """
        batch_size, N = u_true.shape
        tx_u = np.zeros(N, dtype=bool) # True at positions where U is transmitted, False otherwise
        tx_v = np.zeros(N, dtype=bool) # True at positions where V is transmitted, False otherwise
        tx_u[np.array(Ax, dtype=np.int64)] = True
        tx_v[np.array(Ay, dtype=np.int64)] = True

        u_hat = np.zeros_like(u_true, dtype=np.int8)
        v_hat = np.zeros_like(v_true, dtype=np.int8)
        x_hat = np.zeros_like(u_true, dtype=np.int8)
        y_hat = np.zeros_like(v_true, dtype=np.int8)
        ent_u = np.zeros_like(u_true, dtype=np.float64)
        ent_v = np.zeros_like(v_true, dtype=np.float64)

        for b in range(batch_size):
            out = self._decode_single(
                u_true=u_true[b],
                v_true=v_true[b],
                tx_u=tx_u,
                tx_v=tx_v,
                chain_param=chain_param,
                use_true_past=use_true_past,
            )
            u_hat[b] = out["u_hat"]
            v_hat[b] = out["v_hat"]
            x_hat[b] = out["x_hat"]
            y_hat[b] = out["y_hat"]
            ent_u[b] = out["Hu"]
            ent_v[b] = out["Hv"]

        return {
            "u_hat": u_hat,
            "v_hat": v_hat,
            "x_hat": x_hat,
            "y_hat": y_hat,
            "Hu": ent_u,
            "Hv": ent_v,
        }

    # ------------------------------------------------------------------
    # Design
    # ------------------------------------------------------------------
    def estimate_synthetic_entropies(self, n, batch, mc_design, chain_param):
        """
        Genie-aided source-coding design.

        For each Monte Carlo block we decode under the merged chain while forcing
        all past decisions to their true values. This estimates
          H(U_j | past) and H(V_j | past)
        induced by the chosen monotone chain.
        """
        N = 1 << n
        n_batches = max(1, int(math.ceil(mc_design / batch)))
        Hu_acc = np.zeros(N, dtype=np.float64)
        Hv_acc = np.zeros(N, dtype=np.float64)

        for _ in range(n_batches):
            X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
            x = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
            y = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
            u, v = self.encode(x, y, N)
            dec = self.decode_block_batch(
                u_true=u,
                v_true=v,
                Ax=np.array([], dtype=np.int64),
                Ay=np.array([], dtype=np.int64),
                chain_param=chain_param,
                use_true_past=True,
            )
            Hu_acc += np.mean(dec["Hu"], axis=0)
            Hv_acc += np.mean(dec["Hv"], axis=0)

        Hu = Hu_acc / n_batches
        Hv = Hv_acc / n_batches
        return {
            "Hu": Hu,
            "Hv": Hv,
            "Rx_chain": float(np.mean(Hu)),
            "Ry_chain": float(np.mean(Hv)),
            "N": N,
        }

    def construct_code(self, n, rate_margin, chain_param, mc_design, batch,
                       target_fer=None):
        """
        Design transmitted-index sets for X and Y.

        Two modes, selected by whether `target_fer` is given:

        Mode 1 — fixed rate_margin (original behaviour, target_fer=None):
            Rx_design = Rx_chain + rate_margin
            Ry_design = Ry_chain + rate_margin * slope   (same slope)

        Mode 2 — target FER (target_fer is not None):
            Uses the union bound

                FER ≤ Σ_{j frozen U} h^{-1}(Hu[j])
                      + Σ_{j frozen V} h^{-1}(Hv[j])

            to find the *minimum* kx (on the fixed slope Ry/Rx = slope) such
            that the predicted FER ≤ target_fer.  This avoids any rate sweep.
        """
        stats = self.estimate_synthetic_entropies(
            n=n,
            batch=batch,
            mc_design=mc_design,
            chain_param=chain_param,
        )

        N        = stats["N"]
        Hu       = stats["Hu"]
        Hv       = stats["Hv"]
        Rx_chain = float(stats["Rx_chain"])
        Ry_chain = float(stats["Ry_chain"])
        eps      = 1e-12
        slope    = Ry_chain / max(Rx_chain, eps)

        # ── indices sorted by descending entropy (best candidates to transmit) ──
        sort_u = np.argsort(-Hu)   # position of best→worst U channels
        sort_v = np.argsort(-Hv)

        if target_fer is not None:
            # ── Mode 2: entropy-based FER targeting ──────────────────────────
            # We use Hu[j] directly as the per-position error estimate rather
            # than h^{-1}(Hu[j]).  Empirically Hu[j] / h^{-1}(Hu[j]) ≈ 6-7×
            # for the entropy values that arise here, which matches the observed
            # gap between the genie-aided bound and actual SC FER caused by
            # error propagation.  Using Hu[j] therefore gives a more realistic
            # prediction and a design that actually hits the target.
            #
            # The sum Σ_{j frozen} Hu[j] acts as the predicted FER proxy:
            #   predicted_fer ≈ Σ_{j ∉ Ax} Hu[j]  +  Σ_{j ∉ Ay} Hv[j]
            pe_u = np.array([float(Hu[j]) for j in sort_u])   # descending order
            pe_v = np.array([float(Hv[j]) for j in sort_v])

            # suffix_u[kx] = Σ_{j=kx}^{N-1} pe_u[j]  (FER proxy when |Ax|=kx)
            # append 0 so that suffix[N] = 0 (no frozen positions)
            suffix_u = np.append(np.cumsum(pe_u[::-1])[::-1], 0.0)
            suffix_v = np.append(np.cumsum(pe_v[::-1])[::-1], 0.0)

            # ── Phase 1: binary search along the fixed slope ─────────────────
            # Both suffix sums decrease monotonically as kx (and ky) grow.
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

            # ── Phase 2: fallback 1D search if slope boundary was hit ─────────
            # When kx=N the slope forces ky = N*slope < N, which may leave too
            # many frozen V positions.  With kx fixed at N (all X transmitted,
            # suffix_u[N]=0) we search over ky independently to hit the target.
            # The symmetric case (ky=N, kx under-determined) is already resolved
            # correctly by Phase 1 since suffix_v[N]=0 once ky is clamped to N.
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
            Rx = min(max(Rx_chain + rate_margin,          0.0), 1.0)
            Ry = min(max(Ry_chain + rate_margin * slope,  0.0), 1.0)
            kx = max(0, min(N, int(round(Rx * N))))
            ky = max(0, min(N, int(round(Ry * N))))
            predicted_fer = None
            rate_margin_used = float(rate_margin)

        Ax = np.sort(sort_u[:kx])
        Ay = np.sort(sort_v[:ky])

        return {
            "Hu": Hu,
            "Hv": Hv,
            "Ax": Ax,
            "Ay": Ay,
            "Rx_chain":     Rx_chain,
            "Ry_chain":     Ry_chain,
            "slope":        float(slope),
            "rate_margin":  rate_margin_used,
            "Rx_design":    float(kx / N),
            "Ry_design":    float(ky / N),
            "predicted_fer": predicted_fer,
        }

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------
    def forward_eval(self, batch, N, Ax, Ay, chain_param):
        X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
        x = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
        y = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
        u, v = self.encode(x, y, N)
        dec = self.decode_block_batch(
            u_true=u,
            v_true=v,
            Ax=Ax,
            Ay=Ay,
            chain_param=chain_param,
            use_true_past=False,
        )

        x_err = (dec["x_hat"] != x).astype(np.float64)
        y_err = (dec["y_hat"] != y).astype(np.float64)
        block_err = np.logical_or(
            np.any(x_err > 0, axis=1),
            np.any(y_err > 0, axis=1)
        ).astype(np.float64)

        return {
            "ber_x": float(np.mean(x_err)),
            "ber_y": float(np.mean(y_err)),
            "ber": float(np.mean(np.concatenate([x_err.reshape(-1), y_err.reshape(-1)]))),
            "fer": float(np.mean(block_err)),
        }

    def eval(self, Ns, chain_param=None, rate_margin=0.0, batch=100,
             mc_length=10000, mc_design=500, target_fer=None):
        results = []

        for n in Ns:
            N = 1 << n
            i = N // 2 if chain_param is None else int(round(float(chain_param) * N))

            if not (0 <= i <= N):
                raise ValueError(f"For N={N}, chain_param must be in [0, {N}]")

            mode = f"target_fer={target_fer:.2e}" if target_fer is not None \
                   else f"rate_margin={rate_margin}"
            print(f"\n=== Slepian–Wolf polar evaluation: n={n}, N={N}, "
                  f"chain_param={i}, {mode} ===")

            t0 = time()
            design = self.construct_code(
                n=n,
                rate_margin=rate_margin,
                chain_param=chain_param,
                mc_design=mc_design,
                target_fer=target_fer,
                batch=batch,
            )
            design_time = time() - t0

            Ax = design["Ax"]
            Ay = design["Ay"]

            print(
                f"Natural chain rates  : Rx≈{design['Rx_chain']:.4f}, "
                f"Ry≈{design['Ry_chain']:.4f}, "
                f"slope≈{design['slope']:.4f}"
            )
            print(
                f"Rate margin          : dR={design['rate_margin']:.4f}"
            )
            print(
                f"Chosen operating rates: Rx={design['Rx_design']:.4f}, "
                f"Ry={design['Ry_design']:.4f}, "
                f"slope≈{design['Ry_design'] / max(design['Rx_design'], 1e-12):.4f}"
            )
            print(f"Transmitted indices   : |Ax|={len(Ax)} / {N}, |Ay|={len(Ay)} / {N}")

            n_batches = max(1, int(math.ceil(mc_length / batch)))

            ber_x_vals = []
            ber_y_vals = []
            ber_vals = []
            fer_vals = []

            t1 = time()
            for t in range(n_batches):
                stats = self.forward_eval(
                    batch=batch,
                    N=N,
                    Ax=Ax,
                    Ay=Ay,
                    chain_param=chain_param,
                )

                ber_x_vals.append(stats["ber_x"])
                ber_y_vals.append(stats["ber_y"])
                ber_vals.append(stats["ber"])
                fer_vals.append(stats["fer"])

                if (t + 1) % max(1, n_batches // 10) == 0 or t == n_batches - 1:
                    print(
                        f"  progress {t + 1:4d}/{n_batches:4d} | "
                        f"BER={np.mean(ber_vals):.3e} FER={np.mean(fer_vals):.3e}"
                    )

            mc_time = time() - t1

            res = {
                "n": n,
                "N": N,
                "chain_param": i,
                "Rx_chain":    float(design["Rx_chain"]),
                "Ry_chain":    float(design["Ry_chain"]),
                "slope":       float(design["slope"]),
                "rate_margin": float(design["rate_margin"]),
                "Rx_design":   float(design["Rx_design"]),
                "Ry_design":   float(design["Ry_design"]),
                "predicted_fer": design["predicted_fer"],
                "ber_x": float(np.mean(ber_x_vals)),
                "ber_y": float(np.mean(ber_y_vals)),
                "ber":   float(np.mean(ber_vals)),
                "fer":   float(np.mean(fer_vals)),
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
# Successive Cancellation List (SCL) decoder for two-user Slepian–Wolf
# =============================================================================

class PolarCodeSlepianWolf_list(PolarCodeSlepianWolf):
    """
    SCL extension of PolarCodeSlepianWolf.

    All design, encoding, and entropy-estimation methods are inherited from
    PolarCodeSlepianWolf unchanged.  Only the per-block decode is overridden:
    when use_true_past=False (normal eval), the list decoder is used;
    when use_true_past=True (genie-aided entropy estimation for code design),
    the standard SC decoder is used so that the design procedure is unaffected.

    Path metric
    -----------
    PM = Σ log P(U_i = chosen | past)   over all U-chain steps
       + Σ log P(V_j = chosen | past)   over all V-chain steps

    At transmitted positions the received bit is forced (no branching, but the
    log-probability is still accumulated so the metric is comparable across
    paths).  At frozen (non-transmitted) positions the list forks into two
    candidates (bit=0, bit=1) and is pruned to `list_size` survivors after
    each such fork.
    """

    def __init__(self, source, batch=100, list_size=4, config=None, *args, **kwargs):
        super().__init__(source=source, batch=batch, config=config,*args, **kwargs)
        self.list_size = int(list_size)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    @staticmethod
    def _clone_graph(src: _CompGraphSW) -> _CompGraphSW:
        """
        Fast manual deep-copy of a _CompGraphSW.

        Copies every edge array so the clone is fully independent of the
        source graph.  Avoids Python copy.deepcopy overhead.
        """
        obj = object.__new__(_CompGraphSW)
        obj.n        = src.n
        obj.N        = src.N
        obj.edge_data = [
            e.copy() if e is not None else None for e in src.edge_data
        ]
        obj.dec_head = src.dec_head
        return obj

    # ------------------------------------------------------------------
    # SCL decode
    # ------------------------------------------------------------------
    def _decode_single(self, u_true, v_true, tx_u, tx_v, chain_param, use_true_past):
        """
        Dispatch: SC for entropy estimation (use_true_past=True), else SCL.
        """
        if use_true_past:
            return super()._decode_single(
                u_true, v_true, tx_u, tx_v, chain_param, use_true_past
            )
        return self._scl_decode(u_true, v_true, tx_u, tx_v, chain_param)

    def _scl_decode(self, u_true, v_true, tx_u, tx_v, chain_param):
        """
        Successive Cancellation List decode for one block.

        Maintains up to `self.list_size` paths.  Each path carries:
          - graph   : an independent _CompGraphSW belief-propagation graph
          - u_hat   : partial U decisions so far
          - v_hat   : partial V decisions so far
          - pm      : accumulated log-probability path metric
          - ent_u   : per-position entropy estimates (for the best path)
          - ent_v   : per-position entropy estimates (for the best path)
        """
        N = int(u_true.shape[0])
        n = int(round(math.log2(N)))
        chain = self._build_chain(N, chain_param)
        L = self.list_size

        # Initialise a single path
        init_graph = _CompGraphSW(n=n, log_root_pair=self._root_prior(N))
        for j in range(N):
            init_graph.edge_data[N + j][0] = self._leaf_tensor(None, None)

        paths = [{
            "graph": init_graph,
            "u_hat": np.full(N, -1, dtype=np.int8),
            "v_hat": np.full(N, -1, dtype=np.int8),
            "pm":    0.0,
            "ent_u": np.zeros(N, dtype=np.float64),
            "ent_v": np.zeros(N, dtype=np.float64),
        }]

        for pos in chain:
            user     = pos.user
            leaf_idx = pos.index
            leaf_edge = leaf_idx + N
            is_tx = bool(tx_u[leaf_idx] if user == "U" else tx_v[leaf_idx])

            # ── Phase 1: advance every path to this leaf & compute posterior ──
            # We do this before cloning so each path's graph is in the correct
            # state (step_to + calc_left/right applied).
            posteriors = []  # (lp0, lp1, entropy) per path
            for path in paths:
                g = path["graph"]
                target_vertex = leaf_edge >> 1
                g.step_to(target_vertex)
                temp = g.edge_data[leaf_edge][0].copy()
                if leaf_edge & 1 == 0:
                    g.calc_left(target_vertex)
                else:
                    g.calc_right(target_vertex)
                top_down = g.edge_data[leaf_edge][0]
                combined = _norm_prod_single(top_down, temp)
                log_marg = self._marginalize(combined[None, ...], user)
                lp0 = float(log_marg[0, 0])
                lp1 = float(log_marg[0, 1])
                entropy = self._binary_entropy_from_log_marg(log_marg)[0]
                posteriors.append((lp0, lp1, entropy))

            # ── Phase 2: build candidate list ──────────────────────────────────
            candidates = []

            for path, (lp0, lp1, entropy) in zip(paths, posteriors):

                if is_tx:
                    # Known bit — no branching
                    bit = int(u_true[leaf_idx] if user == "U" else v_true[leaf_idx])
                    lp  = lp0 if bit == 0 else lp1
                    path["pm"] += lp
                    if user == "U":
                        path["ent_u"][leaf_idx] = entropy
                        path["u_hat"][leaf_idx] = bit
                        u_val = bit
                        v_val = (None if path["v_hat"][leaf_idx] < 0
                                 else int(path["v_hat"][leaf_idx]))
                    else:
                        path["ent_v"][leaf_idx] = entropy
                        path["v_hat"][leaf_idx] = bit
                        v_val = bit
                        u_val = (None if path["u_hat"][leaf_idx] < 0
                                 else int(path["u_hat"][leaf_idx]))
                    path["graph"].edge_data[leaf_edge][0] = self._leaf_tensor(u_val, v_val)
                    candidates.append(path)

                else:
                    # Frozen position — fork into bit=0 and bit=1
                    # Clone the current path state (after step_to/calc but before
                    # any leaf-tensor write) so both branches are independent.
                    clone_graph = self._clone_graph(path["graph"])
                    clone_u_hat = path["u_hat"].copy()
                    clone_v_hat = path["v_hat"].copy()
                    clone_pm    = path["pm"]
                    clone_eu    = path["ent_u"].copy()
                    clone_ev    = path["ent_v"].copy()

                    for bit, lp, g, uh, vh, eu, ev, is_clone in (
                        (0, lp0,
                         path["graph"], path["u_hat"], path["v_hat"],
                         path["ent_u"], path["ent_v"], False),
                        (1, lp1,
                         clone_graph, clone_u_hat, clone_v_hat,
                         clone_eu, clone_ev, True),
                    ):
                        pm_new = (clone_pm if is_clone else path["pm"]) + lp
                        if user == "U":
                            eu[leaf_idx] = entropy
                            uh[leaf_idx] = bit
                            u_val = bit
                            v_val = None if vh[leaf_idx] < 0 else int(vh[leaf_idx])
                        else:
                            ev[leaf_idx] = entropy
                            vh[leaf_idx] = bit
                            v_val = bit
                            u_val = None if uh[leaf_idx] < 0 else int(uh[leaf_idx])
                        g.edge_data[leaf_edge][0] = self._leaf_tensor(u_val, v_val)

                        new_path = (
                            {"graph": g, "u_hat": uh, "v_hat": vh,
                             "pm": pm_new, "ent_u": eu, "ent_v": ev}
                            if is_clone
                            else path
                        )
                        if not is_clone:
                            new_path["pm"] = pm_new
                        candidates.append(new_path)

            # ── Phase 3: prune to top-L survivors ─────────────────────────────
            if len(candidates) > L:
                candidates.sort(key=lambda p: p["pm"], reverse=True)
                candidates = candidates[:L]
            paths = candidates

        # ── Select the path with the highest PM ───────────────────────────────
        best  = max(paths, key=lambda p: p["pm"])
        u_hat = best["u_hat"]
        v_hat = best["v_hat"]
        x_hat = self.transform_inv(u_hat, N)
        y_hat = self.transform_inv(v_hat, N)
        return {
            "u_hat": u_hat,
            "v_hat": v_hat,
            "x_hat": x_hat,
            "y_hat": y_hat,
            "Hu":    best["ent_u"],
            "Hv":    best["ent_v"],
        }


# =============================================================================
# Batched computational graph — flat buffer, all L paths simultaneously
# =============================================================================

class _CompGraphSW_L:
    """
    Batched _CompGraphSW using a single flat buffer of shape (L, T, 2, 2).

    All 2N-1 edge arrays are packed contiguously along the second axis.
    Pre-computed integer arrays _off[beta] and _sz[beta] locate each edge.

    Speedup vs the list version:
    - __init__  : 1 allocation instead of 2N-1
    - calc_*    : in-place slice writes — zero allocations per tree step
    - select_paths: self.flat = self.flat[sel_idx]  — ONE numpy call
    """

    def __init__(self, n: int, log_root_pair: np.ndarray, L: int):
        self.n = n
        self.N = N = 1 << n
        self.L = L

        # Pre-compute edge offsets and sizes (indexed by beta = 1..2N-1)
        _off = np.zeros(2 * N, dtype=np.intp)
        _sz  = np.zeros(2 * N, dtype=np.intp)
        off  = 0
        for beta in range(1, 2 * N):
            level      = beta.bit_length() - 1
            size       = N >> level
            _off[beta] = off
            _sz[beta]  = size
            off       += size
        self._off = _off
        self._sz  = _sz
        total     = int(off)   # = N * (n + 1)

        # Single flat buffer  (L, total, 2, 2)
        self.flat = np.full((L, total, 2, 2), _LOG_QUARTER, dtype=np.float64)

        # Write the normalised root into slot 1
        br   = _bit_reversal_perm(n)
        root = log_root_pair[br].copy()               # (N, 2, 2)
        totals = np.logaddexp(
            np.logaddexp(root[:, 0, 0], root[:, 0, 1]),
            np.logaddexp(root[:, 1, 0], root[:, 1, 1]),
        )
        finite = np.isfinite(totals)
        root[finite] -= totals[finite, None, None]
        o1 = int(_off[1])
        self.flat[:, o1 : o1 + N] = root              # broadcast over L

        self.dec_head = 1

    # ------------------------------------------------------------------
    # Convenience inline accessors
    # ------------------------------------------------------------------
    def _e(self, beta: int) -> np.ndarray:
        """Return the (L, size, 2, 2) view for edge beta."""
        o, s = int(self._off[beta]), int(self._sz[beta])
        return self.flat[:, o : o + s]

    # ------------------------------------------------------------------
    # Batched tree operations — in-place writes, zero allocations
    # ------------------------------------------------------------------
    def calc_left(self, beta: int) -> None:
        po, pl = int(self._off[beta]),       int(self._sz[beta])       # parent
        ro, rl = int(self._off[2*beta+1]),   int(self._sz[2*beta+1])  # right
        lo     = int(self._off[2*beta])                                 # left out
        L      = self.L
        l      = rl
        parent_r = self.flat[:, po+l : po+2*l]          # (L, l, 2, 2)
        right    = self.flat[:, ro   : ro+l   ]          # (L, l, 2, 2)
        parent_l = self.flat[:, po   : po+l   ]          # (L, l, 2, 2)
        temp = _norm_prod_batch(parent_r.reshape(-1, 2, 2),
                                right.reshape(-1, 2, 2)).reshape(L, l, 2, 2)
        self.flat[:, lo : lo+l] = _circ_conv_batch(
            parent_l.reshape(-1, 2, 2), temp.reshape(-1, 2, 2),
        ).reshape(L, l, 2, 2)

    def calc_right(self, beta: int) -> None:
        po     = int(self._off[beta])
        lo, ll = int(self._off[2*beta]),   int(self._sz[2*beta])    # left
        ro     = int(self._off[2*beta+1])                            # right out
        L, l   = self.L, ll
        left     = self.flat[:, lo   : lo+l  ]          # (L, l, 2, 2)
        parent_l = self.flat[:, po   : po+l  ]          # (L, l, 2, 2)
        parent_r = self.flat[:, po+l : po+2*l]          # (L, l, 2, 2)
        temp = _circ_conv_batch(left.reshape(-1, 2, 2),
                                parent_l.reshape(-1, 2, 2)).reshape(L, l, 2, 2)
        self.flat[:, ro : ro+l] = _norm_prod_batch(
            parent_r.reshape(-1, 2, 2), temp.reshape(-1, 2, 2),
        ).reshape(L, l, 2, 2)

    def calc_parent(self, beta: int) -> None:
        lo, ll = int(self._off[2*beta]),   int(self._sz[2*beta])
        ro     = int(self._off[2*beta+1])
        po     = int(self._off[beta])
        L, l   = self.L, ll
        left  = self.flat[:, lo : lo+l]                 # (L, l, 2, 2)
        right = self.flat[:, ro : ro+l]                 # (L, l, 2, 2)
        self.flat[:, po : po+l] = _circ_conv_batch(
            left.reshape(-1, 2, 2), right.reshape(-1, 2, 2),
        ).reshape(L, l, 2, 2)
        self.flat[:, po+l : po+2*l] = right             # right half unchanged

    # ------------------------------------------------------------------
    # Tree navigation — identical logic to _CompGraphSW
    # ------------------------------------------------------------------
    def _get_path(self, current: int, target: int) -> List[int]:
        if current == target:
            return []
        path_up:   List[int] = []
        path_down: List[int] = []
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
        path = self._get_path(self.dec_head, target)
        for beta in path:
            self._step_one(beta)
        self.dec_head = target

    # ------------------------------------------------------------------
    # Path selection — single numpy fancy-index on the flat buffer
    # ------------------------------------------------------------------
    def select_paths(self, sel_idx: np.ndarray) -> None:
        """
        Rearrange / duplicate path slots across the whole flat buffer in one
        numpy call.  sel_idx: int array of shape (L,) with values in 0..L-1.
        """
        self.flat = self.flat[sel_idx]


# =============================================================================
# Fast batched SCL — same interface as PolarCodeSlepianWolf_list
# =============================================================================

class PolarCodeSlepianWolf_list_fast(PolarCodeSlepianWolf_list):
    """
    Drop-in replacement for PolarCodeSlepianWolf_list that uses a single
    batched _CompGraphSW_L graph so all L paths advance in lock-step.

    Speedup sources vs the original list decoder
    --------------------------------------------
    1. Graph operations (calc_left/right) run once per chain step on arrays of
       shape (L, size, 2, 2) instead of L separate (size, 2, 2) calls.
    2. Path selection uses numpy fancy-indexing (select_paths) instead of
       Python deepcopy of L independent graph objects.
    3. Leaf-tensor updates are fully vectorised via precomputed lookup tables;
       no Python loop over L paths.

    Everything else (construct_code, eval, estimate_synthetic_entropies,
    _decode_single dispatch) is inherited unchanged.
    """

    # ------------------------------------------------------------------
    # Pre-build leaf-tensor lookup tables once per instance
    # ------------------------------------------------------------------
    def __init__(self, *args, use_crc=0, crc_len=8, sscl_threshold=0.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_crc        = int(use_crc)
        self.crc_len        = int(crc_len)
        self.sscl_threshold = float(sscl_threshold)

        # leaf_U[u_bit, v_state+1] — use when deciding U, V may be known
        # leaf_V[v_bit, u_state+1] — use when deciding V, U may be known
        # v_state / u_state in {-1, 0, 1}  →  index in {0, 1, 2}
        self._leaf_U = np.full((2, 3, 2, 2), _NEG_INF, dtype=np.float64)
        self._leaf_V = np.full((2, 3, 2, 2), _NEG_INF, dtype=np.float64)
        for b in (0, 1):
            for vs, v_val in enumerate((None, 0, 1)):
                self._leaf_U[b, vs] = self._leaf_tensor(b, v_val)
            for us, u_val in enumerate((None, 0, 1)):
                self._leaf_V[b, us] = self._leaf_tensor(u_val, b)

    # ------------------------------------------------------------------
    # List-aware code design
    # ------------------------------------------------------------------
    def construct_code(self, n, rate_margin, chain_param, mc_design, batch,
                       target_fer=None):
        """
        List-aware code design.

        Mode 1 (target_fer=None): inherited rate-margin path.

        Mode 2 (target_fer given):
          Step 1 — run entropy estimation (once, same as parent).
          Step 2 — compute kx_sc analytically via the SC entropy proxy.
                   This gives the SC-designed upper bound on the required rate.
          Step 3 — SCL binary search in [kx_chain, kx_sc] with a small pilot.
                   The range is narrow (O(log N) steps) so overhead is small.
                   Effective threshold = max(target_fer, 1/pilot) so that
                   the pilot is large enough to reliably detect at least one
                   error at the threshold level.
        """
        if target_fer is None:
            return super().construct_code(
                n, rate_margin, chain_param, mc_design, batch, target_fer=None)

        # ── Step 1: entropy estimation ─────────────────────────────────────────
        stats    = self.estimate_synthetic_entropies(
            n=n, batch=batch, mc_design=mc_design, chain_param=chain_param)
        N        = stats["N"]
        Hu       = stats["Hu"]
        Hv       = stats["Hv"]
        Rx_chain = float(stats["Rx_chain"])
        Ry_chain = float(stats["Ry_chain"])
        slope    = Ry_chain / max(Rx_chain, 1e-12)
        sort_u   = np.argsort(-Hu)
        sort_v   = np.argsort(-Hv)

        # ── Step 2: SC entropy proxy → kx_sc ──────────────────────────────────
        pe_u     = np.array([float(Hu[j]) for j in sort_u])
        pe_v     = np.array([float(Hv[j]) for j in sort_v])
        suffix_u = np.append(np.cumsum(pe_u[::-1])[::-1], 0.0)
        suffix_v = np.append(np.cumsum(pe_v[::-1])[::-1], 0.0)

        lo_sc, hi_sc = 0, N
        while lo_sc < hi_sc:
            mid = (lo_sc + hi_sc) // 2
            ky_mid = min(N, int(round(mid * slope)))
            if suffix_u[mid] + suffix_v[ky_mid] <= target_fer:
                hi_sc = mid
            else:
                lo_sc = mid + 1
        kx_sc = lo_sc   # SC-designed rate (upper bound for SCL)

        # Chain-rate kx (entropy limit) — search floor
        kx_chain = max(0, int(round(N * Rx_chain)) - 5)

        # ── Step 3: SCL binary search in [kx_chain, kx_sc] ────────────────────
        # pilot ≥ 200 blocks so that a 7%-FER code gives ~14 expected errors,
        # keeping it reliably above the threshold and preventing the noisy
        # "1 error by luck" false acceptance that a 45-block pilot causes.
        # effective threshold = max(target_fer, 1/pilot) ≈ 0.5% for pilot=200.
        pilot         = max(2, 200 // batch) * batch   # ≥ 200 blocks, divisible
        eff_threshold = max(target_fer, 1.0 / pilot)
        n_steps       = max(1, int(round(math.log2(max(2, kx_sc - kx_chain)))))

        def _scl_fer(kx):
            ky   = min(N, int(round(kx * slope)))
            Ax_t = np.sort(sort_u[:kx])
            Ay_t = np.sort(sort_v[:ky])
            tx_u = np.zeros(N, dtype=bool)
            tx_v = np.zeros(N, dtype=bool)
            if len(Ax_t): tx_u[Ax_t] = True
            if len(Ay_t): tx_v[Ay_t] = True
            errs = 0
            for _ in range(pilot // batch):
                X_tf, Y_tf = self.source.sample_block(N=N, batch=batch)
                x = np.squeeze(X_tf.numpy(), axis=-1).astype(np.int8)
                y = np.squeeze(Y_tf.numpy(), axis=-1).astype(np.int8)
                u, v = self.encode(x, y, N)
                dec  = self.decode_block_batch(u, v, Ax_t, Ay_t, chain_param,
                                               use_true_past=False)
                errs += int(np.sum(
                    np.logical_or(np.any(dec["x_hat"] != x, axis=1),
                                  np.any(dec["y_hat"] != y, axis=1))
                ))
            return errs / pilot

        print(f"  [SCL design] target={target_fer:.2e}, L={self.list_size}, "
              f"use_crc={self.use_crc} | SC proxy → kx_sc={kx_sc}/{N} "
              f"| SCL search kx=[{kx_chain},{kx_sc}] "
              f"(≤{n_steps} steps, pilot={pilot}, threshold={eff_threshold:.2e})")

        lo, hi = kx_chain, kx_sc
        while lo < hi:
            mid = (lo + hi) // 2
            fer = _scl_fer(mid)
            ky_mid = min(N, int(round(mid * slope)))
            print(f"    kx={mid:4d}/{N}  Rx={mid/N:.4f}  ky={ky_mid}/{N}  "
                  f"Ry={ky_mid/N:.4f}  SCL FER≈{fer:.3e}")
            if fer <= eff_threshold:
                hi = mid
            else:
                lo = mid + 1

        kx = lo
        ky = min(N, int(round(kx * slope)))
        Ax = np.sort(sort_u[:kx])
        Ay = np.sort(sort_v[:ky])
        predicted_fer = float(suffix_u[kx] + suffix_v[ky])

        print(f"  [SCL design] chosen kx={kx}/{N} Rx={kx/N:.4f} "
              f"(SC proxy had kx_sc={kx_sc}/{N} Rx={kx_sc/N:.4f})")

        return {
            "Hu": Hu, "Hv": Hv, "Ax": Ax, "Ay": Ay,
            "Rx_chain":      Rx_chain,
            "Ry_chain":      Ry_chain,
            "slope":         float(slope),
            "rate_margin":   float(kx / N - Rx_chain),
            "Rx_design":     float(kx / N),
            "Ry_design":     float(ky / N),
            "predicted_fer": predicted_fer,
        }

    @staticmethod
    def _compute_crc(x_bits, crc_len):
        """CRC of a 1-D binary (0/1) array; returns an integer in [0, 2^crc_len)."""
        n = len(x_bits)
        pad = (8 - n % 8) % 8
        padded = np.concatenate([x_bits.astype(np.uint8),
                                  np.zeros(pad, dtype=np.uint8)])
        packed = np.packbits(padded)
        return binascii.crc32(packed.tobytes()) & ((1 << crc_len) - 1)

    # ------------------------------------------------------------------
    # Batched SCL decode
    # ------------------------------------------------------------------
    def _scl_decode(self, u_true, v_true, tx_u, tx_v, chain_param):
        N  = int(u_true.shape[0])
        n  = int(round(math.log2(N)))
        chain = self._build_chain(N, chain_param)
        L  = self.list_size

        graph = _CompGraphSW_L(n=n, log_root_pair=self._root_prior(N), L=L)
        _off  = graph._off      # pre-computed edge offsets

        # Initialise all leaf tensors to fully unknown — one broadcast write
        leaf_unk = self._leaf_tensor(None, None)          # (2, 2)
        for j in range(N):
            graph.flat[:, int(_off[N + j]), :, :] = leaf_unk

        # Batched state arrays  (L, N)
        u_hat = np.full((L, N), -1, dtype=np.int8)
        v_hat = np.full((L, N), -1, dtype=np.int8)
        ent_u = np.zeros((L, N), dtype=np.float64)
        ent_v = np.zeros((L, N), dtype=np.float64)

        # Path metrics — only path 0 is active; rest are -inf
        pm = np.full(L, -np.inf, dtype=np.float64)
        pm[0] = 0.0

        for pos in chain:
            user      = pos.user
            leaf_idx  = pos.index
            leaf_edge = leaf_idx + N
            is_tx     = bool(tx_u[leaf_idx] if user == "U" else tx_v[leaf_idx])
            lo        = int(_off[leaf_edge])   # flat index of this leaf (size=1)

            # ── advance all L paths together ──────────────────────────────────
            target_vertex = leaf_edge >> 1
            graph.step_to(target_vertex)

            temp     = graph.flat[:, lo, :, :].copy()       # (L,2,2) bottom-up
            if leaf_edge & 1 == 0:
                graph.calc_left(target_vertex)
            else:
                graph.calc_right(target_vertex)
            top_down = graph.flat[:, lo, :, :]               # (L,2,2) top-down
            combined = _norm_prod_batch(top_down, temp)       # (L,2,2) posterior

            log_marg = self._marginalize(combined, user)      # (L,2)
            entropy  = self._binary_entropy_from_log_marg(log_marg)  # (L,)

            if is_tx:
                # ── known bit: update all L paths identically ─────────────────
                bit = int(u_true[leaf_idx] if user == "U" else v_true[leaf_idx])
                pm += log_marg[:, bit]

                if user == "U":
                    u_hat[:, leaf_idx] = bit
                    ent_u[:, leaf_idx] = entropy
                    v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                    graph.flat[:, lo, :, :] = self._leaf_U[bit, v_states]
                else:
                    v_hat[:, leaf_idx] = bit
                    ent_v[:, leaf_idx] = entropy
                    u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                    graph.flat[:, lo, :, :] = self._leaf_V[bit, u_states]

            else:
                # ── frozen position ────────────────────────────────────────────
                if self.sscl_threshold > 0 and np.max(entropy) < self.sscl_threshold:
                    # SSCL fast-path: all paths are confident → MAP only, no copy
                    map_bit = (log_marg[:, 1] > log_marg[:, 0]).astype(np.int8)  # (L,)
                    pm += log_marg[np.arange(L), map_bit.astype(np.intp)]
                    if user == "U":
                        u_hat[:, leaf_idx] = map_bit
                        ent_u[:, leaf_idx] = entropy
                        v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_U[map_bit, v_states]
                    else:
                        v_hat[:, leaf_idx] = map_bit
                        ent_v[:, leaf_idx] = entropy
                        u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_V[map_bit, u_states]
                else:
                    # Full branch-and-prune
                    # candidates 0..L-1: (path_i, bit=0);  L..2L-1: (path_i, bit=1)
                    cand_pm  = np.concatenate([pm + log_marg[:, 0],
                                               pm + log_marg[:, 1]])   # (2L,)
                    sel      = np.argsort(cand_pm)[::-1][:L]           # top-L indices
                    sel_path = sel % L                                   # source slot
                    sel_bit  = (sel // L).astype(np.int8)               # decided bit

                    # rearrange: ONE numpy call on the flat buffer + small arrays
                    graph.select_paths(sel_path)
                    u_hat = u_hat[sel_path]
                    v_hat = v_hat[sel_path]
                    ent_u = ent_u[sel_path]
                    ent_v = ent_v[sel_path]
                    pm    = cand_pm[sel]

                    if user == "U":
                        u_hat[:, leaf_idx] = sel_bit
                        ent_u[:, leaf_idx] = entropy[sel_path]
                        v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_U[sel_bit, v_states]
                    else:
                        v_hat[:, leaf_idx] = sel_bit
                        ent_v[:, leaf_idx] = entropy[sel_path]
                        u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_V[sel_bit, u_states]

        # ── select surviving path with highest PM (optionally CRC-aided) ─────
        best = int(np.argmax(pm))
        if self.use_crc:
            x_true      = self.transform_inv(u_true, N)
            crc_ref     = self._compute_crc(x_true, self.crc_len)
            x_hat_all   = self.transform_inv(u_hat, N)   # (L, N)
            for l in np.argsort(pm)[::-1]:
                if self._compute_crc(x_hat_all[l], self.crc_len) == crc_ref:
                    best = l
                    break
        x_hat = self.transform_inv(u_hat[best], N)
        y_hat = self.transform_inv(v_hat[best], N)
        return {
            "u_hat": u_hat[best],
            "v_hat": v_hat[best],
            "x_hat": x_hat,
            "y_hat": y_hat,
            "Hu":    ent_u[best],
            "Hv":    ent_v[best],
        }

    # ------------------------------------------------------------------
    # Fully vectorised batch decode — processes B blocks simultaneously
    # ------------------------------------------------------------------
    def decode_block_batch(self, u_true, v_true, Ax, Ay, chain_param,
                           use_true_past=False):
        """
        Override the base-class loop with a fully vectorised batch SCL decode.

        For entropy estimation (use_true_past=True) the SC path is used
        (list is unnecessary there).  For normal evaluation every block in
        the batch is decoded jointly: all B × L paths share a single
        (B·L, total, 2, 2) flat buffer and advance in lock-step through
        the chain, eliminating the Python loop over blocks entirely.
        """
        B, N = u_true.shape
        tx_u = np.zeros(N, dtype=bool)
        tx_v = np.zeros(N, dtype=bool)
        tx_u[np.array(Ax, dtype=np.int64)] = True
        tx_v[np.array(Ay, dtype=np.int64)] = True

        if use_true_past:
            # SC decode: delegate to grandparent (no list needed)
            return PolarCodeSlepianWolf.decode_block_batch(
                self, u_true, v_true, Ax, Ay, chain_param, use_true_past=True)

        return self._scl_decode_batch(u_true, v_true, tx_u, tx_v, chain_param)

    def _scl_decode_batch(self, u_true, v_true, tx_u, tx_v, chain_param):
        """
        SCL decode for a full batch of B blocks in one pass.

        Graph buffer shape : (B·L, total, 2, 2)
        State arrays shape : (B·L, N)   — path bl = b*L + l belongs to block b
        Path metrics shape : (B·L,)

        Invariant: graph.flat[b*L + l] stores path l of block b.
        Path selection is expressed as a flat 1-D index to avoid non-contiguous
        advanced-indexing pitfalls with 3-D state arrays.
        """
        B, N  = u_true.shape
        n     = int(round(math.log2(N)))
        chain = self._build_chain(N, chain_param)
        L     = self.list_size
        BL    = B * L

        # ── graph for all B·L paths ────────────────────────────────────
        graph = _CompGraphSW_L(n=n, log_root_pair=self._root_prior(N), L=BL)
        _off  = graph._off

        leaf_unk = self._leaf_tensor(None, None)
        for j in range(N):
            graph.flat[:, int(_off[N + j]), :, :] = leaf_unk

        # ── state  (BL, N) ────────────────────────────────────────────
        u_hat = np.full((BL, N), -1, dtype=np.int8)
        v_hat = np.full((BL, N), -1, dtype=np.int8)
        ent_u = np.zeros((BL, N), dtype=np.float64)
        ent_v = np.zeros((BL, N), dtype=np.float64)

        # path metrics (BL,) — only path 0 of each block active initially
        pm = np.full(BL, -np.inf, dtype=np.float64)
        for b in range(B):
            pm[b * L] = 0.0

        # precomputed helpers
        bl_idx    = np.arange(BL)                  # (BL,)
        b_idx     = np.arange(B)                   # (B,)
        block_of  = np.repeat(b_idx, L)            # (BL,) block_of[bl] = bl // L

        # ── main decode loop ──────────────────────────────────────────
        for pos in chain:
            user      = pos.user
            leaf_idx  = pos.index
            leaf_edge = leaf_idx + N
            lo        = int(_off[leaf_edge])
            is_tx     = bool(tx_u[leaf_idx] if user == "U" else tx_v[leaf_idx])

            # advance all B·L paths together
            target_vertex = leaf_edge >> 1
            graph.step_to(target_vertex)

            temp     = graph.flat[:, lo, :, :].copy()   # (BL, 2, 2)
            if leaf_edge & 1 == 0:
                graph.calc_left(target_vertex)
            else:
                graph.calc_right(target_vertex)
            top_down = graph.flat[:, lo, :, :]           # (BL, 2, 2)
            combined = _norm_prod_batch(top_down, temp)  # (BL, 2, 2)

            log_marg = self._marginalize(combined, user)  # (BL, 2)
            entropy  = self._binary_entropy_from_log_marg(log_marg)  # (BL,)

            if is_tx:
                # ── known bit: one true bit per block, same for all L paths ──
                bit_b  = (u_true[:, leaf_idx] if user == "U"
                          else v_true[:, leaf_idx])          # (B,)
                bit_bl = bit_b[block_of].astype(np.intp)    # (BL,) expand per path

                # pm[bl] += log P(true bit | path bl)
                pm += log_marg[bl_idx, bit_bl]              # (BL,)

                if user == "U":
                    u_hat[:, leaf_idx] = bit_bl.astype(np.int8)
                    ent_u[:, leaf_idx] = entropy
                    v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                    leaf_t   = self._leaf_U[bit_bl, v_states]  # (BL, 2, 2)
                else:
                    v_hat[:, leaf_idx] = bit_bl.astype(np.int8)
                    ent_v[:, leaf_idx] = entropy
                    u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                    leaf_t   = self._leaf_V[bit_bl, u_states]  # (BL, 2, 2)

                graph.flat[:, lo, :, :] = leaf_t

            else:
                # ── frozen: branch and prune independently per block ───
                pm_bl  = pm.reshape(B, L)             # (B, L)
                lm_bl  = log_marg.reshape(B, L, 2)    # (B, L, 2)
                ent_bl = entropy.reshape(B, L)         # (B, L)

                if self.sscl_threshold > 0 and np.max(ent_bl) < self.sscl_threshold:
                    # SSCL fast-path: all BL paths are confident → MAP only, no copy
                    map_bit = (lm_bl[:, :, 1] > lm_bl[:, :, 0]).astype(np.int8)  # (B, L)
                    map_flat = map_bit.ravel()                                      # (BL,)
                    pm += log_marg[bl_idx, map_flat.astype(np.intp)]
                    if user == "U":
                        u_hat[:, leaf_idx] = map_flat
                        ent_u[:, leaf_idx] = entropy
                        v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_U[map_flat, v_states]
                    else:
                        v_hat[:, leaf_idx] = map_flat
                        ent_v[:, leaf_idx] = entropy
                        u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                        graph.flat[:, lo, :, :] = self._leaf_V[map_flat, u_states]
                else:
                    # Full branch-and-prune
                    # 2L candidates per block: first L → bit=0, last L → bit=1
                    cand_pm = np.concatenate([
                        pm_bl + lm_bl[:, :, 0],
                        pm_bl + lm_bl[:, :, 1],
                    ], axis=1)                             # (B, 2L)

                    sel      = np.argsort(cand_pm, axis=1)[:, ::-1][:, :L]  # (B, L)
                    sel_path = sel % L                     # old path index within block
                    sel_bit  = (sel // L).astype(np.int8) # decided bit

                    # build flat BL selection index
                    flat_sel = (b_idx[:, None] * L + sel_path).ravel()  # (BL,)

                    # rearrange graph and state in one flat fancy-index each
                    graph.flat = graph.flat[flat_sel]
                    u_hat = u_hat[flat_sel]
                    v_hat = v_hat[flat_sel]
                    ent_u = ent_u[flat_sel]
                    ent_v = ent_v[flat_sel]
                    pm    = cand_pm[b_idx[:, None], sel].ravel()  # (BL,)

                    sel_bit_flat = sel_bit.ravel()                         # (BL,)
                    ent_sel      = ent_bl[b_idx[:, None], sel_path].ravel()  # (BL,)

                    if user == "U":
                        u_hat[:, leaf_idx] = sel_bit_flat
                        ent_u[:, leaf_idx] = ent_sel
                        v_states = (v_hat[:, leaf_idx] + 1).astype(np.intp)
                        leaf_t   = self._leaf_U[sel_bit_flat, v_states]  # (BL, 2, 2)
                    else:
                        v_hat[:, leaf_idx] = sel_bit_flat
                        ent_v[:, leaf_idx] = ent_sel
                        u_states = (u_hat[:, leaf_idx] + 1).astype(np.intp)
                        leaf_t   = self._leaf_V[sel_bit_flat, u_states]  # (BL, 2, 2)

                    graph.flat[:, lo, :, :] = leaf_t

        # ── select best path per block (optionally CRC-aided) ─────────────
        pm_bl = pm.reshape(B, L)
        best  = np.argmax(pm_bl, axis=1)         # (B,) — default: highest PM

        if self.use_crc:
            x_true_all = self.transform_inv(u_true, N)   # (B, N)
            x_hat_all  = self.transform_inv(u_hat,  N)   # (BL, N)
            for b in range(B):
                crc_ref = self._compute_crc(x_true_all[b], self.crc_len)
                for l in np.argsort(pm_bl[b])[::-1]:
                    if self._compute_crc(x_hat_all[b * L + l], self.crc_len) == crc_ref:
                        best[b] = l
                        break
                # if no path passes CRC, best[b] stays as argmax(pm_bl[b])

        flat_best = b_idx * L + best             # (B,)
        u_out = u_hat[flat_best]                 # (B, N)
        v_out = v_hat[flat_best]
        return {
            "u_hat": u_out,
            "v_hat": v_out,
            "x_hat": self.transform_inv(u_out, N),
            "y_hat": self.transform_inv(v_out, N),
            "Hu":    ent_u[flat_best],
            "Hv":    ent_v[flat_best],
        }
