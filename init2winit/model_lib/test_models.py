# coding=utf-8
# Copyright 2026 The init2winit Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for models.py.

"""

import copy
import functools
import itertools
import os
from unittest import mock

from absl.testing import absltest
from absl.testing import parameterized
import flax.linen as nn
from init2winit import utils
from init2winit.init_lib import initializers
from init2winit.model_lib import deepspeech
from init2winit.model_lib import dlrm
from init2winit.model_lib import model_utils
from init2winit.model_lib import models
from init2winit.model_lib import rope_nanodo
from init2winit.trainer_lib import training_algorithm
import jax
from jax.experimental import mesh_utils
from jax.flatten_util import ravel_pytree
import jax.numpy as jnp
import jax.tree_util
import jraph
from ml_collections.config_dict import config_dict
import numpy as np

HIDDEN_SIZES = (50, 50)

INPUT_SHAPE = {
    'classification': (64, 32, 32, 3),
    'autoencoder': (64, 28, 28, 1),
    'convolutional_autoencoder': (64, 28, 28, 1),
}
OUTPUT_SHAPE = {
    'classification': (5,),
    'autoencoder': (784,),
    'convolutional_autoencoder': (28, 28, 1),
}

DATA_HPS = {
    'adabelief_densenet': {
        'input_shape': (32, 32, 3),
        'num_layers': 1,
        'growth_rate': 1,
        'output_shape': (5,),
        'batch_size': 1,
    },
    'adabelief_resnet': {
        'input_shape': (32, 32, 3),
        'num_layers': 1,
        'output_shape': (5,),
    },
    'adabelief_vgg': {
        'input_shape': (32, 32, 3),
        'num_layers': 1,
        'output_shape': (5,),
    },
    'autoencoder': {
        'input_shape': (28, 28, 1),
        'output_shape': (784,),
    },
    'nanodo': {
        'input_shape': (32,),
        'output_shape': (32, 32000),
        'vocab_size': 32000,
    },
    'conformer': {
        'input_shape': [(1600,), (1600,)],
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (-1, 32),
        'vocab_size': 32,
        'tokenizer_type': 'SPM',
        'tokenizer_vocab_path': '/mock/wpm.vocab',
        'num_encoder_layers': 1,
    },
    'mlcommons_conformer': {
        'input_shape': [(1600,), (1600,)],
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (-1, 32),
        'vocab_size': 32,
        'tokenizer_type': 'SPM',
        'tokenizer_vocab_path': '/mock/wpm.vocab',
        'num_encoder_layers': 1,
    },
    'convolutional_autoencoder': {
        'input_shape': (28, 28, 1),
        'output_shape': (28, 28, 1),
    },
    'deepspeech': {
        'input_shape': [(1600,), (1600,)],
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (-1, 32),
        'vocab_size': 32,
        'tokenizer_type': 'SPM',
        'tokenizer_vocab_path': '/mock/wpm.vocab',
        'num_lstm_layers': 1,
        'num_ffn_layers': 1,
    },
    'mlcommons_deepspeech': {
        'input_shape': [(1600,), (1600,)],
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (-1, 32),
        'vocab_size': 32,
        'tokenizer_type': 'SPM',
        'tokenizer_vocab_path': '/mock/wpm.vocab',
        'num_lstm_layers': 1,
        'num_ffn_layers': 1,
    },
    'dlrm': {
        'input_shape': (39,),  # Like criteo1tb
    },
    'dlrm_resnet': {
        'input_shape': (39,),  # Like criteo1tb
    },
    'fake_resnet': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'fully_connected': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'gnn': {
        'batch_size': 5,
        'hidden_dims': (10,),
        'input_edge_shape': (5,),
        'input_node_shape': (5,),
        'latent_dim': 10,
        'normalizer': 'batch_norm',
        'output_shape': (5,),
    },
    'local_attention_transformer': {
        'input_shape': (64,),
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
        'num_decoder_layers': 1,
    },
    'lstm': {
        'input_shape': (32,),
        'max_target_length': 64,
        'output_shape': (16,),
        'sequence_length': 64,
        'vocab_size': 16,
    },
    'max_pooling_cnn': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'mlperf_resnet': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'nqm': {
        'input_shape': (10,),
        'output_shape': (1,),
    },
    'performer': {
        'input_shape': (64,),
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'resnet': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'rope_nanodo': {
        'input_shape': (32,),
        'output_shape': (32, 32000),
        'vocab_size': 32000,
    },
    'mdlm_rope_nanodo': {
        'input_shape': (32,),
        'output_shape': (32, 50258),
        'vocab_size': 50257,
    },
    'simple_cnn': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'transformer': {
        'input_shape': (64,),
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'unet': {
        'input_shape': (64, 64),
        'output_shape': (64, 64),
    },
    'vit': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'wide_resnet': {
        'input_shape': (32, 32, 3),
        'output_shape': (5,),
    },
    'xformer_translate_binary': {
        'dec_num_layers': 2,
        'enc_num_layers': 2,
        'input_shape': [(64,), (64,)],
        'max_eval_target_length': 64,
        'max_predict_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'xformer_translate': {
        'dec_num_layers': 2,
        'enc_num_layers': 2,
        'input_shape': [(64,), (64,)],
        'max_eval_target_length': 64,
        'max_predict_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'xformer_translate_mlc_variant': {
        'dec_num_layers': 2,
        'enc_num_layers': 2,
        'input_shape': [(64,), (64,)],
        'max_eval_target_length': 64,
        'max_predict_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'mlcommons_xformer_translate': {
        'dec_num_layers': 2,
        'enc_num_layers': 2,
        'input_shape': [(64,), (64,)],
        'max_eval_target_length': 64,
        'max_predict_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'transformer_stu': {
        'input_len': 64,
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
    'transformer_stu_tensordot': {
        'input_len': 64,
        'max_eval_target_length': 64,
        'max_target_length': 64,
        'output_shape': (16,),
        'vocab_size': 16,
    },
}

LOSS_NAME = {
    'adabelief_densenet': 'cross_entropy',
    'adabelief_resnet': 'cross_entropy',
    'adabelief_vgg': 'cross_entropy',
    'autoencoder': 'sigmoid_binary_cross_entropy',
    'nanodo': 'cross_entropy',
    'conformer': 'ctc',
    'mlcommons_conformer': 'ctc',
    'convolutional_autoencoder': 'sigmoid_binary_cross_entropy',
    'deepspeech': 'ctc',
    'mlcommons_deepspeech': 'ctc',
    'dlrm': 'sigmoid_binary_cross_entropy',
    'dlrm_resnet': 'sigmoid_binary_cross_entropy',
    'fake_resnet': 'cross_entropy',
    'fully_connected': 'cross_entropy',
    'gnn': 'sigmoid_binary_cross_entropy',
    'local_attention_transformer': 'cross_entropy',
    'lstm': 'cross_entropy',
    'max_pooling_cnn': 'cross_entropy',
    'mlperf_resnet': 'cross_entropy',
    'nqm': 'cross_entropy',
    'performer': 'cross_entropy',
    'resnet': 'cross_entropy',
    'rope_nanodo': 'cross_entropy',
    'mdlm_rope_nanodo': 'passthrough',
    'simple_cnn': 'cross_entropy',
    'transformer': 'cross_entropy',
    'unet': 'mean_absolute_error',
    'vit': 'cross_entropy',
    'wide_resnet': 'cross_entropy',
    'xformer_translate_binary': 'cross_entropy',
    'xformer_translate': 'cross_entropy',
    'xformer_translate_mlc_variant': 'cross_entropy',
    'mlcommons_xformer_translate': 'cross_entropy',
}

METRICS_NAME = {
    'adabelief_densenet': 'classification_metrics',
    'adabelief_resnet': 'classification_metrics',
    'adabelief_vgg': 'classification_metrics',
    'autoencoder': 'binary_autoencoder_metrics',
    'conformer': 'ctc_metrics',
    'mlcommons_conformer': 'ctc_metrics',
    'convolutional_autoencoder': 'binary_autoencoder_metrics',
    'deepspeech': 'ctc_metrics',
    'mlcommons_deepspeech': 'ctc_metrics',
    'dlrm': 'binary_classification_metrics_dlrm_no_auc',
    'dlrm_resnet': 'binary_classification_metrics_dlrm_no_auc',
    'fake_resnet': 'classification_metrics',
    'fully_connected': 'classification_metrics',
    'gnn': 'binary_classification_metrics',
    'local_attention_transformer': 'classification_metrics',
    'lstm': 'classification_metrics',
    'max_pooling_cnn': 'classification_metrics',
    'mlperf_resnet': 'classification_metrics',
    'nqm': 'classification_metrics',
    'performer': 'classification_metrics',
    'resnet': 'classification_metrics',
    'simple_cnn': 'classification_metrics',
    'transformer': 'classification_metrics',
    'nanodo': 'classification_metrics',
    'unet': 'image_reconstruction_metrics',
    'rope_nanodo': 'classification_metrics',
    'mdlm_rope_nanodo': 'mdlm_metrics',
    'vit': 'classification_metrics',
    'wide_resnet': 'classification_metrics',
    'xformer_translate_binary': 'classification_metrics',
    'xformer_translate': 'classification_metrics',
    'mlcommons_xformer_translate': 'classification_metrics',
    'xformer_translate_mlc_variant': 'classification_metrics',
}

os.environ['XLA_FLAGS'] = '--xla_force_host_platform_device_count=8'

NamedSharding = jax.sharding.NamedSharding
P = jax.sharding.PartitionSpec

ParameterType = model_utils.ParameterType

# Automatically test all defined models.
all_models = models._ALL_MODELS.keys()  # pylint: disable=protected-access

autoencoder_models = ['autoencoder', 'convolutional_autoencoder']
text_models = ['transformer', 'performer', 'lstm']
classification_models = [
    'fully_connected',
    'simple_cnn',
    'max_pooling_cnn',
    'wide_resnet',
    'resnet',
    'adabelief_densenet',
    'adabelief_vgg',
    'fake_resnet',
]
binary_classification_models = ['dlrm', 'dlrm_resnet']  # TODO(kasimbeg)
generative_models = ['unet']  # TODO(kasimbeg)

# Model arguments
dtypes = ['bfloat16', 'float32']

# Construct keys for tests for initialization
# TODO(kasimbeg): Add HPS for excluded models and include in tests.
skipped_models = [
    'local_attention_transformer',
    'transformer_stu',
    'transformer_stu_tensordot',
]
# pylint: disable=g-complex-comprehension
model_init_keys = [
    (
        'test_model_{}_dtype_{}'.format(
            model_str,
            dtype,
        ),
        model_str,
        dtype,
    )
    for model_str, dtype in itertools.product(all_models, dtypes)
    if model_str not in skipped_models
]

# Construct keys for tests for forward passes
autoencoder_keys = [('test_{}'.format(m), m) for m in autoencoder_models]
classification_keys = [('test_{}'.format(m), m) for m in classification_models]
binary_classification_keys = [
    ('test_{}'.format(m), m) for m in binary_classification_models
]
text_keys = [
    ('test_{}_{}'.format(m, d), m, d)
    for m, d in itertools.product(text_models, dtypes)
    if d != 'bfloat16' or m == 'transformer'
]
dtype_keys = [('test_{}'.format(t), t) for t in dtypes]
remat_scan_keys = [('test_no_remat_scan', None), ('test_remat_scan', (2, 2))]
dtype_and_remat_scan_keys = [
    ('_'.join([x[0], y[0]]), x[1], y[1])
    for x, y in itertools.product(dtype_keys, remat_scan_keys)
]

# Construct keys for LSTM parameterized test.
# Params are (test_name, hidden_sizes, emb_dim, bidirectional,
# tie_embeddings, projection_layer)
lstm_keys = [
    ('test_lstm_3_layers', [32, 32, 16], 16, False, False, False),
    ('test_lstm_2_layers', [16, 16], 16, False, False, False),
    ('test_lstm_bidirectional', [32, 32, 16], 16, True, False, False),
    ('test_lstm_tie_embedding', [32, 32, 16], 16, False, True, False),
    ('test_lstm_projection', [32, 32, 32], 16, False, False, True),
]


# TODO(kasimbeg): clean this up after get_fake_inputs is implemented for
# all models
def _get_fake_inputs_for_initialization(model, hps):
  """Temporary helper method to get fake inputs for initialization test."""
  fake_inputs_hps = copy.copy(hps)
  fake_inputs_hps.batch_size = 2
  fake_inputs = model.get_fake_inputs(fake_inputs_hps)

  if fake_inputs:
    return fake_inputs
  else:
    raise NotImplementedError(
        'Method get_fake_inputs not implemented for model.'
    )

  return fake_inputs


def _initialize_model(model_str, model_dtype):
  """Initialize a model given a registry name and dtype."""
  model_cls = models.get_model(model_str)
  hps = copy.deepcopy(
      training_algorithm.OptaxTrainingAlgorithm.get_default_training_hparams()
  )
  hps.update(models.get_model_hparams(model_str))
  hps.update(DATA_HPS[model_str])
  if 'input_edge_shape' in hps and 'input_node_shape' in hps:
    hps.input_shape = (hps.input_node_shape, hps.input_edge_shape)
  hps.model_dtype = model_dtype

  with mock.patch(
      'init2winit.dataset_lib.spm_tokenizer.load_tokenizer',
      return_value=mock.MagicMock(),
  ):
    model = model_cls(
        hps,
        dataset_meta_data={'shift_inputs': True, 'causal': True},
        loss_name=LOSS_NAME[model_str],
        metrics_name=METRICS_NAME[model_str],
    )
  rng = jax.random.PRNGKey(0)
  initializer = initializers.get_initializer('noop')
  init_dict = model.initialize(initializer, hps, rng, metrics_logger=None)
  return model, init_dict


class ModelsTest(parameterized.TestCase):
  """Tests for initializers.py."""

  @parameterized.named_parameters(*model_init_keys)
  def test_model_initialization(self, model_str, model_dtype):
    """Test model initializations."""
    _, init_dict = _initialize_model(model_str, model_dtype)
    self.assertNotEmpty(init_dict)

  @parameterized.named_parameters(*classification_keys)
  def test_classification_models(self, model_str):
    """Test forward pass of the image models."""

    model_cls = models.get_model(model_str)
    model_hps = models.get_model_hparams(model_str)
    loss = 'cross_entropy'
    metrics = 'classification_metrics'
    hps = copy.deepcopy(
        training_algorithm.OptaxTrainingAlgorithm.get_default_training_hparams()
    )
    hps.update(model_hps)
    hps.update({'output_shape': OUTPUT_SHAPE['classification']})
    rng = jax.random.PRNGKey(0)
    dropout_rng, params_rng = jax.random.split(rng)
    model = model_cls(hps, {}, loss, metrics)
    xs = jnp.array(np.random.normal(size=INPUT_SHAPE['classification']))
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, xs)
    params = init_dict['params']
    batch_stats = init_dict.get('batch_stats', {})

    # Check that the forward pass works with mutated batch_stats.
    outputs, new_batch_stats = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats},
        xs,
        mutable=['batch_stats'],
        rngs={'dropout': dropout_rng},
        train=True,
    )
    self.assertEqual(
        outputs.shape,
        (INPUT_SHAPE['classification'][0], OUTPUT_SHAPE['classification'][-1]),
    )

    # If it's a batch norm model check the batch stats changed.
    if batch_stats:
      bflat, _ = ravel_pytree(batch_stats)
      new_bflat, _ = ravel_pytree(new_batch_stats)
      self.assertFalse(jnp.array_equal(bflat, new_bflat))

    # Test batch_norm in inference mode.
    outputs = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats}, xs, train=False
    )
    self.assertEqual(
        outputs.shape,
        (INPUT_SHAPE['classification'][0], OUTPUT_SHAPE['classification'][-1]),
    )

  @parameterized.named_parameters(*text_keys)
  def test_text_models(self, model_str, dtype_str):
    """Test forward pass of the transformer model."""

    # TODO(gilmer): Find a clean way to handle small test hparams.
    vocab_size = 16

    small_hps = config_dict.ConfigDict({
        # Architecture Hparams.
        'batch_size': 16,
        'emb_dim': 32,
        'num_heads': 2,
        'num_layers': 3,
        'tie_embeddings': False,
        'projection_layer': False,
        'qkv_dim': 32,
        'label_smoothing': 0.1,
        'mlp_dim': 64,
        'max_target_length': 64,
        'max_eval_target_length': 64,
        'dropout_rate': 0.1,
        'recurrent_dropout_rate': 0.1,
        'residual_connections': False,
        'cell_kwargs': {},
        'attention_dropout_rate': 0.1,
        'momentum': 0.9,
        'normalizer': 'layer_norm',
        'lr_hparams': {'base_lr': 0.005, 'schedule': 'constant'},
        'output_shape': (vocab_size,),
        'model_dtype': dtype_str,
        # Training HParams.
        'l2_decay_factor': 1e-4,
        'decode': False,
        'vocab_size': vocab_size,
        'hidden_sizes': [32, 32, 32],
        'bidirectional': False,
        'normalize_attention': False,
    })

    text_input_shape = (32, 64)  # batch_size, max_target_length
    model_cls = models.get_model(model_str)
    rng = jax.random.PRNGKey(0)
    loss = 'cross_entropy'
    metrics = 'classification_metrics'
    model = model_cls(
        small_hps,
        {'max_len': 64, 'shift_inputs': True, 'causal': True},
        loss,
        metrics,
    )
    xs = jnp.array(
        np.random.randint(size=text_input_shape, low=1, high=vocab_size)
    )
    dropout_rng, params_rng = jax.random.split(rng)

    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, xs)
    params = init_dict['params']
    batch_stats = init_dict.get('batch_stats', {})

    param_type_matches_model_type = jax.tree_util.tree_map(
        lambda x: x.dtype == small_hps.model_dtype, params
    )
    self.assertTrue(
        jax.tree_util.tree_reduce(
            lambda x, y: x and y, param_type_matches_model_type
        )
    )

    # Check that the forward pass works with mutated batch_stats.
    # Due to a bug in flax, this jit is required, otherwise the model errors.
    @jax.jit
    def forward_pass(params, xs, dropout_rng):
      outputs, new_batch_stats = model.flax_module.apply(
          {'params': params, 'batch_stats': batch_stats},
          xs,
          mutable=['batch_stats'],
          capture_intermediates=True,
          rngs={'dropout': dropout_rng},
          train=True,
      )
      return outputs, new_batch_stats

    outputs, new_batch_stats = forward_pass(params, xs, dropout_rng)

    if model_str == 'lstm':
      # This is to accomodate weight tying and mask token of value 0
      expected_output_size = vocab_size + 1
    else:
      expected_output_size = vocab_size

    self.assertEqual(
        outputs.shape,
        (text_input_shape[0], text_input_shape[1], expected_output_size),
    )

    intermediates_type_matches_model_type = jax.tree_util.tree_map(
        lambda x: x.dtype == small_hps.model_dtype,
        new_batch_stats['intermediates'],
    )
    self.assertTrue(
        jax.tree_util.tree_reduce(
            lambda x, y: x and y, intermediates_type_matches_model_type
        )
    )

    # If it's a batch norm model check the batch stats changed.
    if batch_stats:
      bflat, _ = ravel_pytree(batch_stats)
      new_bflat, _ = ravel_pytree(new_batch_stats)
      self.assertFalse(jnp.array_equal(bflat, new_bflat))

    # Test batch_norm in inference mode.
    outputs = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats}, xs, train=False
    )
    self.assertEqual(
        outputs.shape,
        (text_input_shape[0], text_input_shape[1], expected_output_size),
    )

  @parameterized.named_parameters(*dtype_and_remat_scan_keys)
  def test_translate_model(self, dtype_str, remat_scan_lengths):
    """Test forward pass of the translate model."""
    vocab_size = 16

    if remat_scan_lengths:
      num_layers = None
    else:
      num_layers = 2

    small_hps = config_dict.ConfigDict({
        # Architecture Hparams.
        'batch_size': 16,
        'share_embeddings': False,
        'logits_via_embedding': False,
        'emb_dim': 32,
        'num_heads': 2,
        'enc_num_layers': num_layers,
        'dec_num_layers': num_layers,
        'enc_remat_scan_lengths': remat_scan_lengths,
        'dec_remat_scan_lengths': remat_scan_lengths,
        'qkv_dim': 32,
        'label_smoothing': 0.1,
        'mlp_dim': 64,
        'max_target_length': 64,
        'max_eval_target_length': 64,
        'normalizer': 'pre_layer_norm',
        'max_predict_length': 64,
        'dropout_rate': 0.1,
        'attention_dropout_rate': 0.1,
        'momentum': 0.9,
        'lr_hparams': {'base_lr': 0.005, 'schedule': 'constant'},
        'vocab_size': vocab_size,
        'output_shape': (vocab_size,),
        'computation_dtype': dtype_str,
        'model_dtype': dtype_str,
        # Training HParams.
        'l2_decay_factor': 1e-4,
        'enc_self_attn_kernel_init': 'xavier_uniform',
        'dec_self_attn_kernel_init': 'xavier_uniform',
        'dec_cross_attn_kernel_init': 'xavier_uniform',
        'decode': False,
        'normalize_attention': False,
    })
    text_src_input_shape = (32, 64)  # batch_size, max_source_length
    text_tgt_input_shape = (32, 40)  # batch_size, max_target_length
    model_cls = models.get_model('xformer_translate')
    rng = jax.random.PRNGKey(0)
    loss = 'cross_entropy'
    metrics = 'classification_metrics'
    model = model_cls(
        small_hps, {'shift_outputs': True, 'causal': True}, loss, metrics
    )
    xs = jnp.array(
        np.random.randint(size=text_src_input_shape, low=1, high=vocab_size)
    )
    ys = jnp.array(
        np.random.randint(size=text_tgt_input_shape, low=1, high=vocab_size)
    )
    dropout_rng, params_rng = jax.random.split(rng)
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, xs, ys)
    params = init_dict['params']

    param_type_matches_model_type = jax.tree_util.tree_map(
        lambda x: x.dtype == small_hps.model_dtype, params
    )
    self.assertTrue(
        jax.tree_util.tree_reduce(
            lambda x, y: x and y, param_type_matches_model_type
        )
    )

    # Test forward pass.
    @jax.jit
    def forward_pass(params, xs, ys, dropout_rng):
      outputs, intermediates = model.flax_module.apply(
          {'params': params},
          xs,
          ys,
          rngs={'dropout': dropout_rng},
          capture_intermediates=True,
          train=True,
      )
      return outputs, intermediates

    logits, intermediates = forward_pass(params, xs, ys, dropout_rng)
    # Testing only train mode
    # TODO(ankugarg): Add tests for individual encoder/decoder (inference mode).
    self.assertEqual(
        logits.shape,
        (text_tgt_input_shape[0], text_tgt_input_shape[1], vocab_size),
    )

    intermediates_type_matches_model_type = jax.tree_util.tree_map(
        lambda x: x.dtype == small_hps.model_dtype, intermediates
    )
    self.assertTrue(
        jax.tree_util.tree_reduce(
            lambda x, y: x and y, intermediates_type_matches_model_type
        )
    )

  def test_nqm(self):
    """Test the noisy quadratic model."""
    batch_size = 2
    dim = 10
    model_hps = config_dict.ConfigDict(
        dict(
            input_shape=(dim,),
            output_shape=(1,),
            rng_seed=-1,
            hessian_decay_power=1.0,
            noise_decay_power=1.0,
            nqm_mode='diagH_diagC',
            model_dtype='float32',
        )
    )

    model_cls = models.get_model('nqm')
    params_rng = jax.random.PRNGKey(0)
    model = model_cls(model_hps, {}, None, None)
    noise_eps = jnp.array(np.random.normal(size=(batch_size, dim)))
    xs = np.zeros((batch_size, dim))
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    params = model_init_fn({'params': params_rng}, xs)['params']
    model_x = params['x']

    def loss(params, inputs):
      return model.training_cost(params, batch=inputs)

    grad_loss = jax.grad(loss, has_aux=True)

    hessian = np.diag(
        np.array([
            1.0 / np.power(i, model_hps.hessian_decay_power)
            for i in range(1, dim + 1)
        ])
    )
    noise_matrix = np.diag(
        np.array([
            1.0 / np.power(i, model_hps.noise_decay_power / 2.0)
            for i in range(1, dim + 1)
        ])
    )

    noise = jnp.dot(noise_eps, noise_matrix)
    mean_noise = np.mean(noise, axis=0)

    # NQM gradient = Hx + eps   where eps ~ N(0, C / batch_size).
    expected_grad = np.dot(hessian, model_x) + mean_noise

    g = grad_loss(params, {'inputs': noise_eps})[0]['x']

    grad_error = np.sum(np.abs(g - expected_grad))
    self.assertAlmostEqual(grad_error, 0.0, places=5)

  @parameterized.named_parameters(*autoencoder_keys)
  def test_autoencoder_model(self, model_str):
    """Test forward pass of the autoencoder models."""

    model_cls = models.get_model(model_str)
    model_hps = models.get_model_hparams(model_str)
    loss = 'sigmoid_binary_cross_entropy'
    metrics = 'binary_autoencoder_metrics'
    hps = copy.copy(model_hps)
    hps.update({'output_shape': OUTPUT_SHAPE[model_str]})
    params_rng = jax.random.PRNGKey(0)
    model = model_cls(hps, {}, loss, metrics)
    xs = jnp.array(np.random.normal(size=INPUT_SHAPE[model_str]))
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, xs)
    params = init_dict['params']
    batch_stats = init_dict.get('batch_stats', {})

    # Check that the forward pass works with mutated batch_stats.
    outputs, new_batch_stats = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats},
        xs,
        mutable=['batch_stats'],
        train=True,
    )
    self.assertEqual(
        outputs.shape,
        tuple([INPUT_SHAPE[model_str][0]] + list(OUTPUT_SHAPE[model_str])),
    )

    # If it's a batch norm model check the batch stats changed.
    if batch_stats:
      bflat, _ = ravel_pytree(batch_stats)
      new_bflat, _ = ravel_pytree(new_batch_stats)
      self.assertFalse(jnp.array_equal(bflat, new_bflat))

    # Test batch_norm in inference mode.
    outputs = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats}, xs, train=False
    )
    self.assertEqual(
        outputs.shape,
        tuple([INPUT_SHAPE[model_str][0]] + list(OUTPUT_SHAPE[model_str])),
    )

  def test_graph_model(self):
    """Test forward pass of the GNN model."""
    edge_input_shape = (5,)
    node_input_shape = (5,)
    output_shape = (5,)
    model_str = 'gnn'
    model_hps = models.get_model_hparams(model_str)
    model_hps.update({
        'output_shape': output_shape,
        'latent_dim': 10,
        'hidden_dims': (10,),
        'batch_size': 5,
        'normalizer': 'batch_norm',
    })
    model_cls = models.get_model(model_str)
    rng = jax.random.PRNGKey(0)
    dropout_rng, params_rng = jax.random.split(rng)
    loss = 'sigmoid_binary_cross_entropy'
    metrics = 'binary_classification_metrics'
    model = model_cls(model_hps, {}, loss, metrics)

    num_graphs = 5
    node_per_graph = 3
    edge_per_graph = 9
    inputs = jraph.get_fully_connected_graph(
        n_node_per_graph=node_per_graph,
        n_graph=num_graphs,
        node_features=np.ones(
            (num_graphs * node_per_graph,) + node_input_shape
        ),
    )
    inputs = inputs._replace(
        edges=np.ones((num_graphs * edge_per_graph,) + edge_input_shape)
    )
    padded_inputs = jraph.pad_with_graphs(inputs, 20, 50, 7)
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, padded_inputs)
    params = init_dict['params']
    batch_stats = init_dict['batch_stats']

    # Check that the forward pass works with mutated batch_stats.
    outputs, _ = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats},
        padded_inputs,
        mutable=['batch_stats'],
        rngs={'dropout': dropout_rng},
        train=True,
    )
    self.assertEqual(outputs.shape, (7,) + output_shape)

  def test_local_attention_transformer(self):
    """Test forward pass of the local attention transformer."""
    model_str = 'local_attention_transformer'
    model_hps = models.get_model_hparams(model_str)
    model_hps.update({
        'output_shape': (8,),
        'max_target_length': 16,
        'vocab_size': 8,
        'num_decoder_layers': 1,
    })
    model_cls = models.get_model(model_str)
    dropout_rng, params_rng = jax.random.split(jax.random.PRNGKey(0))
    loss = 'cross_entropy'
    metrics = 'classification_metrics'
    model = model_cls(model_hps, {}, loss, metrics)
    inputs = jnp.array(np.random.randint(size=(1, 16), low=1, high=8))
    model_init_fn = jax.jit(
        functools.partial(model.flax_module.init, train=False)
    )
    init_dict = model_init_fn({'params': params_rng}, inputs)
    params = init_dict['params']
    batch_stats = init_dict.get('batch_stats', {})
    outputs, _ = model.flax_module.apply(
        {'params': params, 'batch_stats': batch_stats},
        inputs,
        mutable=['batch_stats'],
        rngs={'dropout': dropout_rng},
        train=True,
    )
    self.assertEqual(outputs.shape, (1, 16, 8))

  @parameterized.named_parameters(*lstm_keys)
  def test_lstm_model(
      self,
      hidden_sizes,
      emb_dim,
      bidirectional,
      tie_embeddings,
      projection_layer,
  ):
    """Test forward pass of the LSTM model."""
    small_model_hps = {
        'emb_dim': emb_dim,
        'hidden_sizes': hidden_sizes,
        'tie_embeddings': tie_embeddings,
        'bidirectional': bidirectional,
        'residual_connections': False,
        'cell_kwargs': {},
        'dropout_rate': 0.1,
        'recurrent_dropout_rate': 0.1,
        'batch_size': 16,
        'model_dtype': 'float32',
        'projection_layer': projection_layer,
    }
    model_cls = models.get_model('lstm')
    hps = models.get_model_hparams('lstm')
    hps.update(DATA_HPS['lstm'])
    hps.update(small_model_hps)

    assert isinstance(hps.hidden_sizes, list)

    # make test input
    input_batch_shape = (hps.batch_size, hps.sequence_length)
    xs = jnp.array(
        np.random.randint(size=input_batch_shape, low=1, high=hps.vocab_size)
    )

    # initialize model
    model = model_cls(
        hps,
        dataset_meta_data={'shift_inputs': True, 'causal': True},
        loss_name=LOSS_NAME['lstm'],
        metrics_name=METRICS_NAME['lstm'],
    )

    fake_input_batch = _get_fake_inputs_for_initialization(model, hps)

    rng = jax.random.PRNGKey(0)
    params_rng, dropout_rng = jax.random.split(rng, num=2)
    model_init_fn = functools.partial(model.flax_module.init, train=False)
    init_dict = model_init_fn(
        {'params': params_rng, 'dropout': dropout_rng}, *fake_input_batch
    )

    params = init_dict['params']
    batch_stats = init_dict.get('batch_stats', {})

    # Check that the forward pass works with mutated batch_stats.
    # Due to a bug in flax, this jit is required, otherwise the model errors.
    @jax.jit
    def forward_pass(params, xs, dropout_rng):
      outputs, new_batch_stats = model.flax_module.apply(
          {'params': params, 'batch_stats': batch_stats},
          xs,
          mutable=['batch_stats'],
          capture_intermediates=True,
          rngs={'dropout': dropout_rng},
          train=True,
      )
      return outputs, new_batch_stats

    outputs, _ = forward_pass(params, xs, dropout_rng)

    # Logit dimension includes mask token to support tying with embedding layer
    expected_output_size = hps.vocab_size + 1
    self.assertEqual(
        outputs.shape,
        (input_batch_shape[0], input_batch_shape[1], expected_output_size),
    )

  def test_vit_model_get_default_sharding(self):
    """Test model get sharding."""
    model_str = 'vit'
    model_dtype = 'float32'
    model, init_dict = _initialize_model(model_str, model_dtype)

    params, _ = init_dict

    host_mesh = jax.sharding.Mesh(
        mesh_utils.create_device_mesh(
            mesh_shape=(len(jax.devices('cpu')),), devices=jax.devices('cpu')
        ),
        ('devices',),
    )

    params_sharding = model.get_sharding(params, host_mesh)
    self.assertEqual(params_sharding, nn.get_sharding(params, host_mesh))

  def test_vit_model_apply_sharding_overrides_failure(self):
    """Test model get sharding."""
    model_str = 'vit'
    model_dtype = 'float32'
    model, init_dict = _initialize_model(model_str, model_dtype)

    params, _ = init_dict

    host_mesh = jax.sharding.Mesh(
        mesh_utils.create_device_mesh(
            mesh_shape=(len(jax.devices('cpu')),), devices=jax.devices('cpu')
        ),
        ('devices',),
    )

    # bias is 1d but partition spec is 2d
    bad_overrides = {
        ParameterType.BIAS: NamedSharding(host_mesh, P(None, 'devices')),
    }

    error = None

    # pylint: disable=protected-access
    try:
      _ = model._apply_sharding_overrides(
          params, host_mesh, nn.get_sharding(params, host_mesh), bad_overrides
      )
    except ValueError as e:
      error = e

    self.assertEqual(
        str(error),
        'Param shape (1536,) is not compatible with sharding '
        "NamedSharding(mesh=Mesh('devices': 8, axis_types=(Auto,)), "
        "spec=P(None, 'devices'), memory_kind=device)",
    )

    good_overrides = {
        ParameterType.WEIGHT: NamedSharding(host_mesh, P(None, 'devices')),
    }

    overriden_shardings = model._apply_sharding_overrides(
        params, host_mesh, nn.get_sharding(params, host_mesh), good_overrides
    )

    self.assertEqual(
        overriden_shardings['Transformer']['encoderblock_0']['MlpBlock_3'][
            'Dense_0'
        ]['kernel'],
        NamedSharding(host_mesh, P(None, 'devices')),
    )

  def test_vit_params_shapes(self):
    """Test model parameter types."""
    model_str = 'vit'
    model_dtype = 'float32'
    model, _ = _initialize_model(model_str, model_dtype)
    expected = {
        'Transformer': {
            'encoder_norm': {
                'bias': model_utils.ShapeTuple((384,)),
                'scale': model_utils.ShapeTuple((384,)),
            },
        },
        'conv_patch_extract': {
            'bias': model_utils.ShapeTuple((384,)),
            'kernel': model_utils.ShapeTuple((
                16,
                16,
                3,
                384,
            )),
        },
        'head': {
            'bias': model_utils.ShapeTuple((1000,)),
            'kernel': model_utils.ShapeTuple((384, 1000)),
        },
        'pre_logits': {
            'bias': model_utils.ShapeTuple((384,)),
            'kernel': model_utils.ShapeTuple((384, 384)),
        },
    }
    expected_block = {
        'LayerNorm_0': {
            'bias': model_utils.ShapeTuple((384,)),
            'scale': model_utils.ShapeTuple((384,)),
        },
        'LayerNorm_1': {
            'bias': model_utils.ShapeTuple((384,)),
            'scale': model_utils.ShapeTuple((384,)),
        },
        'MlpBlock_3': {
            'Dense_0': {
                'bias': model_utils.ShapeTuple((1536,)),
                'kernel': model_utils.ShapeTuple((384, 1536)),
            },
            'Dense_1': {
                'bias': model_utils.ShapeTuple((384,)),
                'kernel': model_utils.ShapeTuple((1536, 384)),
            },
        },
        'MultiHeadDotProductAttention_1': {
            'key': {
                'bias': model_utils.ShapeTuple((6, 64)),
                'kernel': model_utils.ShapeTuple((384, 6, 64)),
            },
            'out': {
                'bias': model_utils.ShapeTuple((384,)),
                'kernel': model_utils.ShapeTuple((6, 64, 384)),
            },
            'query': {
                'bias': model_utils.ShapeTuple((6, 64)),
                'kernel': model_utils.ShapeTuple((384, 6, 64)),
            },
            'value': {
                'bias': model_utils.ShapeTuple((6, 64)),
                'kernel': model_utils.ShapeTuple((384, 6, 64)),
            },
        },
    }
    for li in range(12):
      expected['Transformer'][f'encoderblock_{li}'] = expected_block
    self.assertEqual(model.param_shapes, expected)

  def test_vit_params_types(self):
    """Test model parameter types."""
    model_str = 'vit'
    model_dtype = 'float32'
    model, _ = _initialize_model(model_str, model_dtype)
    expected = {
        'Transformer': {
            'encoder_norm': {
                'bias': model_utils.ParameterType.LAYER_NORM_BIAS,
                'scale': model_utils.ParameterType.LAYER_NORM_SCALE,
            },
        },
        'conv_patch_extract': {
            'bias': model_utils.ParameterType.BIAS,
            'kernel': model_utils.ParameterType.CONV_WEIGHT,
        },
        'head': {
            'bias': model_utils.ParameterType.BIAS,
            'kernel': model_utils.ParameterType.WEIGHT,
        },
        'pre_logits': {
            'bias': model_utils.ParameterType.BIAS,
            'kernel': model_utils.ParameterType.WEIGHT,
        },
    }
    expected_block = {
        'LayerNorm_0': {
            'bias': model_utils.ParameterType.LAYER_NORM_BIAS,
            'scale': model_utils.ParameterType.LAYER_NORM_SCALE,
        },
        'LayerNorm_1': {
            'bias': model_utils.ParameterType.LAYER_NORM_BIAS,
            'scale': model_utils.ParameterType.LAYER_NORM_SCALE,
        },
        'MlpBlock_3': {
            'Dense_0': {
                'bias': model_utils.ParameterType.BIAS,
                'kernel': model_utils.ParameterType.WEIGHT,
            },
            'Dense_1': {
                'bias': model_utils.ParameterType.BIAS,
                'kernel': model_utils.ParameterType.WEIGHT,
            },
        },
        'MultiHeadDotProductAttention_1': {
            'key': {
                'bias': model_utils.ParameterType.ATTENTION_BIAS,
                'kernel': model_utils.ParameterType.ATTENTION_K,
            },
            'out': {
                'bias': model_utils.ParameterType.ATTENTION_BIAS,
                'kernel': model_utils.ParameterType.ATTENTION_OUT,
            },
            'query': {
                'bias': model_utils.ParameterType.ATTENTION_BIAS,
                'kernel': model_utils.ParameterType.ATTENTION_Q,
            },
            'value': {
                'bias': model_utils.ParameterType.ATTENTION_BIAS,
                'kernel': model_utils.ParameterType.ATTENTION_V,
            },
        },
    }
    for li in range(12):
      expected['Transformer'][f'encoderblock_{li}'] = expected_block
    self.assertEqual(model.params_types, expected)

  def test_mlperf_resnet_params_types(self):
    """Test model parameter types."""
    model_str = 'mlperf_resnet'
    model_dtype = 'float32'
    model, _ = _initialize_model(model_str, model_dtype)
    expected = {
        'input_conv': {'kernel': model_utils.ParameterType.CONV_WEIGHT},
        'head': {
            'bias': model_utils.ParameterType.BIAS,
            'kernel': model_utils.ParameterType.WEIGHT,
        },
        'init_bn': {
            'bias': model_utils.ParameterType.BATCH_NORM_BIAS,
            'scale': model_utils.ParameterType.BATCH_NORM_SCALE,
        },
    }
    expected_block = {
        'bn1': {
            'bias': model_utils.ParameterType.BATCH_NORM_BIAS,
            'scale': model_utils.ParameterType.BATCH_NORM_SCALE,
        },
        'bn2': {
            'bias': model_utils.ParameterType.BATCH_NORM_BIAS,
            'scale': model_utils.ParameterType.BATCH_NORM_SCALE,
        },
        'bn3': {
            'bias': model_utils.ParameterType.BATCH_NORM_BIAS,
            'scale': model_utils.ParameterType.BATCH_NORM_SCALE,
        },
        'conv1': {'kernel': model_utils.ParameterType.CONV_WEIGHT},
        'conv2': {'kernel': model_utils.ParameterType.CONV_WEIGHT},
        'conv3': {'kernel': model_utils.ParameterType.CONV_WEIGHT},
    }
    for li in range(8):
      expected[f'ResidualBlock_{li}'] = copy.deepcopy(expected_block)
      if li % 2 == 0:
        expected[f'ResidualBlock_{li}']['proj_bn'] = {
            'bias': model_utils.ParameterType.BATCH_NORM_BIAS,
            'scale': model_utils.ParameterType.BATCH_NORM_SCALE,
        }
        expected[f'ResidualBlock_{li}']['proj_conv'] = {
            'kernel': model_utils.ParameterType.CONV_WEIGHT,
        }
    self.assertEqual(model.params_types, expected)

  @parameterized.product(
      model_name=['mdlm_rope_nanodo', 'rope_nanodo']
  )
  def test_nanodo_parameter_and_activation_dtypes(self, model_name):
    """Verify that parameters are in model_dtype and activations are in computation_dtype."""
    model_dtype_str = 'float32'
    computation_dtype_str = 'bfloat16'
    model_dtype = utils.dtype_from_str(model_dtype_str)
    computation_dtype = utils.dtype_from_str(computation_dtype_str)

    model_cls = models.get_model(model_name)
    hps = copy.deepcopy(
        training_algorithm.OptaxTrainingAlgorithm.get_default_training_hparams()
    )
    hps.update(models.get_model_hparams(model_name))
    hps.update(DATA_HPS[model_name])
    hps.model_dtype = model_dtype_str
    hps.computation_dtype = computation_dtype_str

    model = model_cls(
        hps,
        dataset_meta_data={'shift_inputs': True, 'causal': True},
        loss_name=LOSS_NAME[model_name],
        metrics_name=METRICS_NAME[model_name],
    )

    rng = jax.random.PRNGKey(0)
    initializer = initializers.get_initializer('noop')
    params, _ = model.initialize(initializer, hps, rng, metrics_logger=None)

    # 1. Verify all parameters are initialized in model_dtype
    mismatched_params = []
    flat_params, _ = jax.tree_util.tree_flatten_with_path(params)
    for path, val in flat_params:
      if hasattr(val, 'dtype') and val.dtype != model_dtype:
        mismatched_params.append((
            jax.tree_util.keystr(path, simple=True, separator='/'),
            str(val.dtype),
        ))

    self.assertEmpty(
        mismatched_params,
        msg=(
            f'Model {model_name} parameters not in model_dtype'
            f' {model_dtype_str}\n: {mismatched_params}'
        ),
    )

    # 2. Run forward pass and capture intermediates to verify activation dtypes
    fake_inputs = _get_fake_inputs_for_initialization(model, hps)
    _, state = model.flax_module.apply(
        {'params': params},
        *fake_inputs,
        train=False,
        capture_intermediates=True,
    )

    # Verify all captured intermediates (activations) are in computation_dtype
    # Note: This checks Embed outputs, TBlock outputs, Attention outputs,
    # Mlp outputs, etc.
    intermediates = state.get('intermediates', {})
    self.assertNotEmpty(
        intermediates, msg=f'No intermediates captured for {model_name}'
    )

    # We check all leaves in the intermediates tree and report detailed
    # mismatches
    mismatched = []
    flat_intermediates, _ = jax.tree_util.tree_flatten_with_path(intermediates)
    for path, val in flat_intermediates:
      if hasattr(val, 'dtype') and val.dtype != computation_dtype:
        mismatched.append((
            jax.tree_util.keystr(path, simple=True, separator='/'),
            str(val.dtype),
        ))

    self.assertEmpty(
        mismatched,
        msg=(
            f'Model {model_name} has mismatched intermediate dtypes:\n'
            f' {mismatched}'
        ),
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='keep_diags_true',
          num_features=4,
          keep_diags=True,
      ),
      dict(
          testcase_name='keep_diags_false',
          num_features=4,
          keep_diags=False,
      ),
      dict(
          testcase_name='single_feature_no_diags',
          num_features=1,
          keep_diags=False,
      ),
  )
  def test_dlrm_dot_interact(self, num_features, keep_diags):
    """Tests that dlrm.dot_interact matches triu_indices forward and backward."""
    rng = jax.random.PRNGKey(0)
    x_key, cotangent_key = jax.random.split(rng)
    concat_features = jax.random.normal(x_key, (3, num_features, 5))

    def reference_dot_interact(features):
      xactions = jnp.matmul(features, jnp.transpose(features, [0, 2, 1]))
      rows, cols = jnp.array(
          jnp.triu_indices(num_features, k=0 if keep_diags else 1),
          dtype=jnp.int32,
      )
      return xactions[:, rows, cols]

    actual = dlrm.dot_interact(concat_features, keep_diags=keep_diags)
    expected = reference_dot_interact(concat_features)
    np.testing.assert_allclose(actual, expected, rtol=1e-6, atol=1e-6)

    cotangent = jax.random.normal(cotangent_key, expected.shape)
    actual_grad = jax.grad(
        lambda x: jnp.sum(
            dlrm.dot_interact(x, keep_diags=keep_diags) * cotangent
        )
    )(concat_features)
    expected_grad = jax.grad(
        lambda x: jnp.sum(reference_dot_interact(x) * cotangent)
    )(concat_features)
    np.testing.assert_allclose(
        actual_grad, expected_grad, rtol=1e-5, atol=1e-5
    )

  @parameterized.named_parameters(
      dict(
          testcase_name='causal_chunked_bf16',
          seq_len=16,
          chunk_size=4,
          is_causal=True,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name='causal_chunked_fp32',
          seq_len=16,
          chunk_size=4,
          is_causal=True,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='non_causal_fallback',
          seq_len=16,
          chunk_size=4,
          is_causal=False,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='short_seq_fallback',
          seq_len=4,
          chunk_size=4,
          is_causal=True,
          dtype=jnp.float32,
      ),
  )
  def test_rope_nanodo_checkpointed_dot_product_attention(
      self, seq_len, chunk_size, is_causal, dtype
  ):
    """Tests that _checkpointed_dot_product_attention matches unchunked DPA."""
    q_key, k_key, v_key, cot_key = jax.random.split(jax.random.PRNGKey(42), 4)
    shape = (2, seq_len, 3, 8)
    query = jax.random.normal(q_key, shape, dtype=dtype)
    key = jax.random.normal(k_key, shape, dtype=dtype)
    value = jax.random.normal(v_key, shape, dtype=dtype)

    def chunked_fn(q, k, v):
      return rope_nanodo._checkpointed_dot_product_attention(  # pylint: disable=protected-access
          q, k, v, is_causal=is_causal, chunk_size=chunk_size
      )

    def reference_fn(q, k, v):
      return jax.nn.dot_product_attention(
          q, k, v, is_causal=is_causal, scale=1.0
      )

    actual = chunked_fn(query, key, value)
    expected = reference_fn(query, key, value)
    tol = 1e-2 if dtype == jnp.bfloat16 else 1e-6
    np.testing.assert_allclose(actual, expected, rtol=tol, atol=tol)

    cotangent = jax.random.normal(cot_key, shape, dtype=dtype)
    actual_grads = jax.grad(
        lambda q, k, v: jnp.sum(
            chunked_fn(q, k, v).astype(jnp.float32)
            * cotangent.astype(jnp.float32)
        ),
        argnums=(0, 1, 2),
    )(query, key, value)
    expected_grads = jax.grad(
        lambda q, k, v: jnp.sum(
            reference_fn(q, k, v).astype(jnp.float32)
            * cotangent.astype(jnp.float32)
        ),
        argnums=(0, 1, 2),
    )(query, key, value)
    for actual_g, expected_g in zip(actual_grads, expected_grads):
      np.testing.assert_allclose(actual_g, expected_g, rtol=tol, atol=tol)

  @parameterized.named_parameters(
      dict(
          testcase_name='even_len_stride2_fp32',
          input_length=16,
          stride=2,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='odd_len_stride2_fp32',
          input_length=17,
          stride=2,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='odd_len_stride2_bf16',
          input_length=17,
          stride=2,
          dtype=jnp.bfloat16,
      ),
      dict(
          testcase_name='rem1_stride3_fp32',
          input_length=16,
          stride=3,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='rem2_stride3_fp32',
          input_length=17,
          stride=3,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='len1_stride2_fp32',
          input_length=1,
          stride=2,
          dtype=jnp.float32,
      ),
      dict(
          testcase_name='stride1_fp32',
          input_length=7,
          stride=1,
          dtype=jnp.float32,
      ),
  )
  def test_deepspeech_conv2d_subsampling_padding_equivalence(
      self, input_length, stride, dtype
  ):
    """Tests that strided padding slicing matches legacy conv_general_dilated."""
    # Row 0: realistic 0/1 padding mask; Row 1: unique per-position values so
    # any index mismatch is caught unambiguously.
    binary_row = (jnp.arange(input_length) >= (input_length // 2)).astype(
        jnp.float32
    )
    index_row = jnp.arange(input_length, dtype=jnp.float32)
    paddings = jnp.stack([binary_row, index_row], axis=0)
    inputs = jnp.ones((2, input_length, 8, 2), dtype=dtype)

    module = deepspeech.Conv2dSubsampling(
        input_channels=2,
        output_channels=4,
        filter_stride=(stride, 2),
        dtype=dtype,
    )
    variables = module.init(jax.random.PRNGKey(0), inputs, paddings, train=True)
    outputs, actual_out_padding = module.apply(
        variables, inputs, paddings, train=False
    )

    pad_len = (input_length + stride - 1) // stride * stride - input_length
    expected_out_padding = jax.lax.conv_general_dilated(
        lhs=paddings[:, :, None],
        rhs=jnp.ones([1, 1, 1]),
        window_strides=(stride,),
        padding=[(0, pad_len)],
        dimension_numbers=('NHC', 'HIO', 'NHC'),
    )
    expected_out_padding = jnp.squeeze(expected_out_padding, axis=-1)

    self.assertEqual(outputs.shape[1], actual_out_padding.shape[1])
    self.assertEqual(actual_out_padding.dtype, expected_out_padding.dtype)
    np.testing.assert_array_equal(actual_out_padding, expected_out_padding)

  @parameterized.named_parameters(
      dict(testcase_name='fp32', dtype=jnp.float32, tol=1e-5),
      dict(testcase_name='bf16', dtype=jnp.bfloat16, tol=2e-2),
  )
  def test_deepspeech_subsample_dense_equivalence(self, dtype, tol):
    """Tests that DeepSpeech Subsample custom dot_general matches nn.Dense."""
    batch_size = 2
    input_length = 12
    input_freq = 20
    encoder_dim = 4
    param_dtype = jnp.float32

    x_key, init_key, bias_key, cot_key = jax.random.split(
        jax.random.PRNGKey(0), 4
    )
    inputs = jax.random.normal(
        x_key, (batch_size, input_length, input_freq), dtype=jnp.float32
    )
    paddings = jnp.array(
        [
            [0.0] * (input_length - 2) + [1.0] * 2,
            [0.0] * (input_length // 2) + [1.0] * (input_length // 2),
        ],
        dtype=jnp.float32,
    )

    config = deepspeech.DeepspeechConfig(
        encoder_dim=encoder_dim,
        dtype=dtype,
        param_dtype=param_dtype,
        input_dropout_rate=0.0,
    )
    subsample = deepspeech.Subsample(config=config)
    ref_subsample = _ReferenceDeepSpeechSubsample(config=config)

    actual_vars = subsample.init(init_key, inputs, paddings, train=False)
    ref_vars = ref_subsample.init(init_key, inputs, paddings, train=False)

    # Verify Dense_0 parameter tree, 2D kernel shape, dtypes, and init values.
    self.assertEqual(
        jax.tree_util.tree_structure(actual_vars),
        jax.tree_util.tree_structure(ref_vars),
    )
    self.assertEqual(
        actual_vars['params']['Dense_0']['kernel'].shape,
        ((input_freq // 4) * encoder_dim, encoder_dim),
    )
    for actual_leaf, ref_leaf in zip(
        jax.tree_util.tree_leaves(actual_vars),
        jax.tree_util.tree_leaves(ref_vars),
        strict=True,
    ):
      self.assertEqual(actual_leaf.shape, ref_leaf.shape)
      self.assertEqual(actual_leaf.dtype, ref_leaf.dtype)
      np.testing.assert_array_equal(actual_leaf, ref_leaf)

    # Use a non-zero Dense_0 bias to exercise full affine projection parity.
    params = copy.deepcopy(actual_vars['params'])
    params['Dense_0'] = dict(params['Dense_0'])
    params['Dense_0']['bias'] = jax.random.normal(
        bias_key, (encoder_dim,), dtype=param_dtype
    )
    variables = {'params': params}

    actual_out, actual_pad = subsample.apply(
        variables, inputs, paddings, train=False
    )
    expected_out, expected_pad = ref_subsample.apply(
        variables, inputs, paddings, train=False
    )

    self.assertEqual(actual_out.shape, expected_out.shape)
    self.assertEqual(actual_out.dtype, dtype)
    np.testing.assert_array_equal(actual_pad, expected_pad)
    np.testing.assert_allclose(
        actual_out.astype(jnp.float32),
        expected_out.astype(jnp.float32),
        rtol=tol,
        atol=tol,
    )

    cotangent = jax.random.normal(cot_key, expected_out.shape, dtype=dtype)
    actual_grad_in, actual_grad_params = jax.grad(
        lambda x, p: jnp.sum(
            subsample.apply({'params': p}, x, paddings, train=False)[0].astype(
                jnp.float32
            )
            * cotangent.astype(jnp.float32)
        ),
        argnums=(0, 1),
    )(inputs, params)
    expected_grad_in, expected_grad_params = jax.grad(
        lambda x, p: jnp.sum(
            ref_subsample.apply({'params': p}, x, paddings, train=False)[
                0
            ].astype(jnp.float32)
            * cotangent.astype(jnp.float32)
        ),
        argnums=(0, 1),
    )(inputs, params)

    np.testing.assert_allclose(
        actual_grad_in, expected_grad_in, rtol=tol, atol=tol
    )
    for actual_g, expected_g in zip(
        jax.tree_util.tree_leaves(actual_grad_params),
        jax.tree_util.tree_leaves(expected_grad_params),
        strict=True,
    ):
      np.testing.assert_allclose(actual_g, expected_g, rtol=tol, atol=tol)


class _ReferenceDeepSpeechSubsample(nn.Module):
  """Reference DeepSpeech Subsample using default nn.Dense."""

  config: deepspeech.DeepspeechConfig

  @nn.compact
  def __call__(self, inputs, output_paddings, train):
    config = self.config
    work_dtype = config.dtype if config.dtype is not None else inputs.dtype
    outputs = jnp.expand_dims(inputs.astype(work_dtype), axis=-1)

    outputs, output_paddings = deepspeech.Conv2dSubsampling(
        encoder_dim=config.encoder_dim,
        dtype=work_dtype,
        param_dtype=config.param_dtype,
        batch_norm_momentum=config.batch_norm_momentum,
        batch_norm_epsilon=config.batch_norm_epsilon,
        input_channels=1,
        output_channels=config.encoder_dim,
        enable_batchnorm=config.enable_subsampling_batchnorm,
        enable_synced_batchnorm=config.enable_synced_batchnorm,
        activation=config.activation,
        name='input_conv',
    )(outputs, output_paddings, train)

    outputs, output_paddings = deepspeech.Conv2dSubsampling(
        encoder_dim=config.encoder_dim,
        dtype=work_dtype,
        param_dtype=config.param_dtype,
        batch_norm_momentum=config.batch_norm_momentum,
        batch_norm_epsilon=config.batch_norm_epsilon,
        input_channels=config.encoder_dim,
        output_channels=config.encoder_dim,
        enable_batchnorm=config.enable_subsampling_batchnorm,
        enable_synced_batchnorm=config.enable_synced_batchnorm,
        activation=config.activation,
    )(outputs, output_paddings, train)

    batch_size, subsampled_lengths, subsampled_dims, channels = outputs.shape
    outputs = jnp.reshape(
        outputs, (batch_size, subsampled_lengths, subsampled_dims * channels)
    )
    outputs = nn.Dense(
        config.encoder_dim,
        use_bias=True,
        dtype=work_dtype,
        param_dtype=config.param_dtype,
        kernel_init=nn.initializers.xavier_uniform(),
    )(outputs)
    return outputs, output_paddings


if __name__ == '__main__':
  absltest.main()
