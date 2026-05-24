"""
sc_sw.py — Run script for Slepian–Wolf Polar Code evaluation.
=============================================================

Evaluates `PolarCodeSlepianWolf` on a joint memoryless source.
"""

import tensorflow as tf
from models.source_models import memoryless_sw
from models.polar_sw import PolarCodeSlepianWolf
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

source = memoryless_sw()

print('\nSlepian–Wolf region (dominant face):')
print(f'  H(X|Y) = {source.H_X_given_Y:.4f} bits  ← min rate for X')
print(f'  H(Y|X) = {source.H_Y_given_X:.4f} bits  ← min rate for Y')
print(f'  H(X)   = {source.H_X:.4f} bits')
print(f'  H(Y)   = {source.H_Y:.4f} bits')

polar = PolarCodeSlepianWolf(source=source, batch=config['batch'])

Ns = config['Ns']
rate_margin = config.get('code_rate', 0.0)
mc_length = config.get('mc_length', 10000)
mc_design = 500
chain_param = config.get('chain_param', None)
if chain_param is not None:
    chain_param = float(chain_param)

polar.eval(
    Ns=Ns,
    chain_param=chain_param,
    rate_margin=rate_margin,
    batch=config['batch'],
    mc_length=mc_length,
    mc_design=mc_design,
)