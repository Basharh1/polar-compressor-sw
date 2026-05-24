"""
sc_sw_list.py — Run script for Slepian–Wolf Polar SCL Code evaluation.
=======================================================================

Evaluates `PolarCodeSlepianWolf_list_fast` on a joint source.

Supported source models (config['source_name']):
  'memoryless_sw'    — i.i.d. joint source  P_{XY}  (default)
  'markov_sw'        — first-order Markov X with memoryless P(Y|X)
  'jointly_markov_sw'— full pair (X_t,Y_t) is first-order Markov (p_switch, p_corr)
"""

import tensorflow as tf
from models.source_models import memoryless_sw, markov_sw, jointly_markov_sw
from models.polar_sw import PolarCodeSlepianWolf_list, PolarCodeSlepianWolf_list_fast
from utils.utils import parse_args, read_configs, print_config, gpu_init, set_wandb
import wandb

tf.keras.backend.set_floatx('float32')

args = parse_args()
gpu_init()
config = read_configs(args)
print_config(config)
set_wandb(config)
wandb.define_metric("N")
wandb.define_metric("ber",   step_metric="N")
wandb.define_metric("ber_x", step_metric="N")
wandb.define_metric("ber_y", step_metric="N")
wandb.define_metric("fer",   step_metric="N")
wandb.define_metric("Rx_chain",  step_metric="N")
wandb.define_metric("Ry_chain",  step_metric="N")
wandb.define_metric("Rx_design", step_metric="N")
wandb.define_metric("Ry_design", step_metric="N")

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

polar = PolarCodeSlepianWolf_list_fast(source=source, batch=config['batch'],
                                      list_size=config.get('list_num', 1),
                                      use_crc=config.get('use_crc', 0),
                                      crc_len=config.get('crc_len', 8),
                                      sscl_threshold=config.get('sscl_threshold', 0.0))

Ns          = config['Ns']
rate_margin = config.get('code_rate', 0.0)
mc_length   = config.get('mc_length', 10000)
mc_design   = 1000
chain_param = config.get('chain_param', None)
if chain_param is not None:
    chain_param = float(chain_param)

target_fer = config.get('target_fer', None)
if target_fer is not None:
    target_fer = float(target_fer)

polar.eval(
    Ns=Ns,
    chain_param=chain_param,
    rate_margin=rate_margin,
    batch=config['batch'],
    mc_length=mc_length,
    mc_design=mc_design,
    target_fer=target_fer,
)