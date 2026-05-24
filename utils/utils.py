import os
import argparse
import json
import numpy as np
import pandas as pd
import tensorflow as tf
import wandb
from models.source_models import MarkovBernoulliBSC_WZ, Markov_work, Bernoulli_bsc_WZ, Gaussian, Bernoulli_bsc, Markov_2_old, MNIST, CorrelatedSource, Markov_2, Markov, Bernoulli, Canterbury, Enwiki8, RandQ, Markov_2alphabet, Markov_qalphabet, Text8, PTB, memoryless_sw


def parse_args():
    argparser = argparse.ArgumentParser(description=__doc__)
    argparser.add_argument('--project', default=None, type=str, help='experiment name')
    argparser.add_argument('--entity', default=None, type=str, help='experiment name')
    argparser.add_argument('--group', default=None, type=str, help='experiment name')
    argparser.add_argument('--nsc_path', default=None, type=str, help='experiment name')
    argparser.add_argument('--design_path', default=None, type=str, help='experiment name')
    argparser.add_argument('--Ns', default=None, type=str, help='experiment name')
    argparser.add_argument('--source_name', default=None, type=str, help='experiment name')
    argparser.add_argument('--isi_length', default=None, type=int, help='experiment name')
    argparser.add_argument('--mc_length', default=None, type=int, help='experiment name')
    argparser.add_argument('--tol', default=None, type=int, help='experiment name')
    argparser.add_argument('--alphabet', default=None, type=int, help='experiment name')
    argparser.add_argument('--alpha', default=None, type=float, help='experiment name')
    argparser.add_argument('--order', default=None, type=int, help='experiment name')
    argparser.add_argument('--distortion', default=None, type=float, help='experiment name')
    argparser.add_argument('--batch', default=None, type=int, help='experiment name')
    argparser.add_argument('--use_new_model', default=None, type=int, help='experiment name')
    argparser.add_argument('--use_jointloss', default=None, type=int, help='experiment name')
    argparser.add_argument('--use_marginal_ce', default=None, type=int, help='Use marginal CE per chain step (0=off, 1=on)')
    argparser.add_argument('--use_mlp_parent', default=None, type=int, help='Use plain MLP for calc_parent (0=off, 1=on)')
    argparser.add_argument('--use_teacher', default=None, type=int, help='Add level-by-level teacher loss (0=off, 1=on)')
    argparser.add_argument('--teacher_weight', default=None, type=float, help='Weight of level-by-level teacher loss')
    argparser.add_argument('--use_hard', default=None, type=int, help='Use hard-masked aux CE at internal nodes (0=off, 1=on)')
    argparser.add_argument('--code_rate', default=None, type=float, help='experiment name')
    argparser.add_argument('--channel_params', default=None, type=float, help='experiment name')
    argparser.add_argument('--rel_err_thr', default=None, type=float, help='experiment name')
    argparser.add_argument('--num_iters_scl', default=None, type=int, help='experiment name')
    argparser.add_argument('--saving_freq', default=None, type=int, help='experiment name')
    argparser.add_argument('--logging_freq', default=None, type=int, help='experiment name')
    argparser.add_argument('--layers_per_op', default=None, type=int, help='experiment name')
    argparser.add_argument('--transform_parm', default=None, type=int, help='experiment name')
    argparser.add_argument('--lr', default=None, type=float, help='experiment name')
    argparser.add_argument('--optimizer', default=None, type=str, help='experiment name')
    argparser.add_argument('--train_block_length', default=None, type=int, help='experiment name')
    argparser.add_argument('--input_state_size', default=None, type=int, help='experiment name')
    argparser.add_argument('--input_distribution', default=None, type=str, help='experiment name')
    argparser.add_argument('--wandb_mode', default=None, type=str, help='experiment name')
    argparser.add_argument('--embedding_size_polar', default=None, type=int, help='experiment name')
    argparser.add_argument('--hidden_polar', default=None, type=int, help='experiment name')
    argparser.add_argument('--list_num', default=None, type=int, help='experiment name')
    argparser.add_argument('--crc', default=None, type=str, help='experiment name')
    argparser.add_argument('--save_model', default=None, type=int, help='experiment name')
    argparser.add_argument('--chain_param', default=None, type=float, help='experiment name')
    argparser.add_argument('--target_fer', default=None, type=float, help='experiment name')
    argparser.add_argument('--sscl_threshold', default=None, type=float, help='experiment name')
    argparser.add_argument('--gradual_learn', default=None, type=int, help='Enable gradual/curriculum learning (0=off, 1=on)')
    args = argparser.parse_args()
    return args


def read_configs(args=None):
    configs_path = "./configs/configs.json"
    with open(configs_path) as json_file:
        config_dict = json.load(json_file)

    if args is not None:
        for key, val in vars(args).items():
            if val is not None:
                if key in config_dict.keys():
                    config_dict[key] = val

    config_dict["Ns"] = eval(config_dict["Ns"])

    return config_dict


def print_config(config):
    for key, val in config.items():
        print("{:25s} | {:40s}".format(key, str(val)))
    print("-" * 70)


def choose_source(name, batch=10, Px=None, alphabet=2, order=1, use_bits=True, **kwargs):
    if name == "bernoulli":
        return Bernoulli(Px=Px)
    if name == "gaussian":
        return Gaussian(mu=0.0, sigma=1.0, q=8)
    elif name == "bernoulli_bsc":
        return Bernoulli_bsc(Px=Px)
    elif name == "bernoulli_bsc_wz":
        return Bernoulli_bsc_WZ(Px=Px)
    elif name == "Markov_bsc_wz":
        return MarkovBernoulliBSC_WZ(p_flip=0.1, side_info=0.2, pi1=0.5)
    elif name == "correlated_source":
        return CorrelatedSource()
    elif name == "Markov":
        return Markov_work(batch_size=batch, p=Px, order=order)
    elif name == "Markov_2":
        return Markov_2_old(batch_size=batch, p=Px)
    elif name == "Canterbury":
        return Canterbury(corpus_path=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..",
                                                   "data", "canterbury"))
    elif name == "enwiki8":
        return Enwiki8()
    elif name == "q_dist":
        return RandQ(alphabet=alphabet)
    elif name == "Markov_2alphabet":
        return Markov_2alphabet(alphabet_x=2, batch_size=batch, p=Px)
    elif name == "Markov_qalphabet":
        return Markov_qalphabet(alphabet_x=7, batch_size=batch, p=Px)
    elif name == "text8":
        split_type = kwargs["split_type"] if 'split_type' in kwargs.keys() else 'train'
        print(split_type)
        return Text8(corpus_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                            "data", "text8"),
                                   split_type=split_type,
                                   use_bits=use_bits)
    elif name == "ptb":
        split_type = kwargs["split_type"] if 'split_type' in kwargs.keys() else 'train'
        print(split_type)
        return PTB(corpus_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          "data", "ptb"),
                                 split_type=split_type,
                                 use_bits=use_bits)
    elif name == "mnist":
        split_type = kwargs["split_type"] if 'split_type' in kwargs.keys() else 'train'
        print(split_type)
        return MNIST(corpus_path=os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                          "data", "mnist"),
                                 split_type=split_type,
                                 use_bits=use_bits)
    elif name == "memoryless_sw":
        return memoryless_sw(Pxy=kwargs.get("Pxy", None))
    else:
        raise ValueError("invalid channel name")


def set_wandb(config):
    wandb.init(project=config["project"],
               entity=config["entity"],
               group=config["group"],
               mode=config['wandb_mode'])

    wandb.config.update(config)
    wandb.define_metric("iter_scl")
    wandb.define_metric("accuracy", step_metric="iter_scl")
    wandb.define_metric("ce", step_metric="iter_scl")
    wandb.define_metric("ce_x", step_metric="iter_scl")
    wandb.define_metric("ce_y", step_metric="iter_scl")
    wandb.define_metric("mi", step_metric="iter_scl")
    wandb.define_metric("mi_MA", step_metric="iter_scl")
    wandb.define_metric("distortion_MA", step_metric="iter_scl")
    wandb.define_metric("loss", step_metric="iter_scl")
    wandb.define_metric("n")
    wandb.define_metric("ber", step_metric="n")
    wandb.define_metric("fer", step_metric="n")
    wandb.define_metric("distortion", step_metric="iter_scl")


def log2wandb(wandb, ber, bler, P, Ns):
    def log_df_as_table(df, name):
        my_table = wandb.Table(columns=df.columns.to_list(), data=df.values)
        wandb.log({name: my_table})

    df_ber = pd.DataFrame(data={"ber": ber, "bler": bler}, index=Ns)
    df_ber.index.name = "n"
    log_df_as_table(df_ber, "ber_table")

    for n, p_err in zip(Ns, P):
        df_bit_ch = pd.DataFrame(data={"error_prob": np.sort(p_err)}, index=np.arange(2 ** n))
        df_bit_ch.index.name = "channel_index"
        log_df_as_table(df_bit_ch, f"bit-channels-{n}")


def gpu_init():
    """ Allows GPU memory growth """

    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            print("Num GPUs Available: ", len(tf.config.experimental.list_physical_devices('GPU')))
            # Currently, memory growth needs to be the same across GPUs
            for gpu in gpus:
                tf.config.experimental.set_memory_growth(gpu, True)
            logical_gpus = tf.config.experimental.list_logical_devices('GPU')
            print(len(gpus), "Physical GPUs,", len(logical_gpus), "Logical GPUs")
        except RuntimeError as e:
            # Memory growth must be set before GPUs have been initialized
            print("GPUS have already been initialized")
