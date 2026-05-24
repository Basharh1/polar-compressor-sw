"""
nsc-sw.py — Run script for Neural Slepian–Wolf Polar Code.
===========================================================

Trains and evaluates NeuralPolarSlepianWolf on a joint source.
Usage mirrors sc-sw.py (analytical counterpart).

Supported source models (config['source_name']):
  'memoryless_sw'     — i.i.d. joint source P_{XY}  (default)
  'markov_sw'         — first-order Markov X with memoryless P(Y|X)
  'jointly_markov_sw' — full pair (X_t,Y_t) is first-order Markov (p_switch, p_corr)
"""

import tensorflow as tf
from models.source_models import memoryless_sw, markov_sw, jointly_markov_sw
from models.polar_nn_sw import (NeuralPolarSlepianWolf, NeuralPolarSlepianWolf_list,
                                NeuralPolarSlepianWolf_positional, NeuralPolarSlepianWolf_jointloss,
                                NeuralPolarSlepianWolf_jointloss_positional,
                                NeuralPolarSlepianWolf_jointloss_hard)
from utils.utils import parse_args, read_configs, print_config, gpu_init, set_wandb
import wandb

tf.keras.backend.set_floatx('float32')

args   = parse_args()
gpu_init()
config = read_configs(args)
print_config(config)
set_wandb(config)
wandb.define_metric("iter_sw")
wandb.define_metric("loss",      step_metric="iter_sw")
wandb.define_metric("lr",        step_metric="iter_sw")
wandb.define_metric("Rx_chain",  step_metric="iter_sw")
wandb.define_metric("Ry_chain",  step_metric="iter_sw")
wandb.define_metric("sum_chain", step_metric="iter_sw")
wandb.define_metric("N")
wandb.define_metric("ber",   step_metric="N")
wandb.define_metric("ber_x", step_metric="N")
wandb.define_metric("ber_y", step_metric="N")
wandb.define_metric("fer",   step_metric="N")

source_name = config.get('source_name', 'memoryless_sw')
if source_name == 'memoryless_sw':
    source = memoryless_sw()
elif source_name == 'markov_sw':
    source = markov_sw(
        p_switch=config.get('p_switch', 0.1),
        p_cross=config.get('p_cross', 0.1),
    )
elif source_name == 'jointly_markov_sw':
    source = jointly_markov_sw(
        p_switch=config.get('p_switch', 0.1),
        p_corr=config.get('p_corr', 0.8),
    )
else:
    raise ValueError(f"Unknown source_name '{source_name}'. "
                     f"Supported: 'memoryless_sw', 'markov_sw', 'jointly_markov_sw'.")

print('\nSlepian–Wolf region (dominant face):')
print(f'  H(X|Y) = {source.H_X_given_Y:.4f} bits  ← min rate for X')
print(f'  H(Y|X) = {source.H_Y_given_X:.4f} bits  ← min rate for Y')
print(f'  H(X)   = {source.H_X:.4f} bits')
print(f'  H(Y)   = {source.H_Y:.4f} bits')

list_num        = config.get('list_num', 1)
use_new_model   = bool(config.get('use_new_model', 0))
use_jointloss   = bool(config.get('use_jointloss', 0))
use_hard        = bool(config.get('use_hard', 0))
if use_jointloss and use_hard:
    nn_cls = NeuralPolarSlepianWolf_jointloss_hard
elif use_jointloss and use_new_model:
    nn_cls = NeuralPolarSlepianWolf_jointloss_positional
elif use_jointloss:
    nn_cls = NeuralPolarSlepianWolf_jointloss
elif use_new_model:
    nn_cls = NeuralPolarSlepianWolf_positional
elif list_num > 1:
    nn_cls = NeuralPolarSlepianWolf_list
else:
    nn_cls = NeuralPolarSlepianWolf
polar_kwargs = dict(
    source=source,
    embedding_size=config.get('embedding_size_polar', 32),
    hidden_size=config.get('hidden_polar', 64),
    layers_per_op=config.get('layers_per_op', 2),
    batch=config['batch'],
    lr=config.get('lr', 1e-3),
    optimizer=config.get('optimizer', 'adam'),
    clip_norm=config.get('clip_norm', 1.0),
)
if use_jointloss or use_hard:
    polar_kwargs['aux_weight'] = config.get('aux_weight', 1.0)
if list_num > 1 and not use_new_model and not use_jointloss:
    polar_kwargs.update(
        list_size=list_num,
        use_crc=config.get('use_crc', 0),
        crc_len=config.get('crc_len', 8),
        sscl_threshold=config.get('sscl_threshold', 0.0),
    )

polar = nn_cls(**polar_kwargs)

# ── chain_param: shared by training, rate-check, and evaluation ───────────────
chain_param = config.get('chain_param', None)
if chain_param is not None:
    chain_param = float(chain_param)

# ── Training ─────────────────────────────────────────────────────────────────
train_N   = config.get('train_block_length') or 16
num_iters = config.get('mc_length', 15000)
nsc_path   = config.get('nsc_path', None)
do_save    = bool(config.get('save_model', 0))
saving_freq = config.get('saving_freq', 3600)

polar.train(
    train_block_length=train_N,
    train_batch=config['batch'],
    num_iters=num_iters,
    logging_freq=config.get('logging_freq', 500),
    chain_param=chain_param,
    load_nsc_path=nsc_path,
    save_model=do_save,
    saving_freq=saving_freq,
)

# ── Evaluation ────────────────────────────────────────────────────────────────
Ns          = config['Ns']
rate_margin = config.get('code_rate', 0.0)
mc_length   = config.get('mc_length', 10000)
mc_design   = 500
target_fer  = config.get('target_fer', None)
if target_fer is not None:
    target_fer = float(target_fer)

polar.eval(
    Ns=Ns,
    chain_param=chain_param,
    rate_margin=rate_margin,
    batch=config['batch'],
    mc_length=mc_length,
    mc_design=mc_design,
    load_nsc_path=None,   # already loaded during train if nsc_path was set
    target_fer=target_fer,
)