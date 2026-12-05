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

"""Infrastructure for callbacks run at evaluation boundaries during training.

Callbacks are split into two categories:
  * Eval callbacks (`callbacks.get_eval_callback`, configured via
    `callback_configs`): score the evaluated model and receive `eval_params`
    (EMA or averaged parameters when `eval_use_ema=True`).
  * Diagnostic callbacks (`callbacks.get_diagnostic_callback`, configured via
    `diagnostic_callback_configs`): inspect training state and always receive
    training parameters (`self._params`).

Callbacks can be stateful and are called by the trainer as follows:

  callback_builder = callbacks.get_eval_callback(config['callback_name'])
  callback = callback_builder(model, params, batch_stats, optimizer_state,
                              dataset, hps, config, train_dir, rng, mesh,
                              finalize_batch_fn)

  callback_metrics = callback.run_eval(params, batch_stats,
                                       optimizer_state, global_step)

We require that each config has a `'callback_name'` field, which the trainer
uses to look up the callback builder. The returned `callback_metrics` dict
must be scalar-valued and is merged into the trainer's eval report.
"""

# TODO(gilmer) Add serialization so that we can checkpoint callback state.


class BaseCallBack:
  """Base callback to specify the required API."""

  def __init__(
      self,
      model,
      params,
      batch_stats,
      optimizer_state,
      dataset,
      hps,
      callback_config,
      train_dir,
      rng,
      mesh,
      finalize_batch_fn,
  ):
    """Defines the API for callback construction."""
    pass

  def run_eval(self, params, batch_stats, optimizer_state, global_step):
    """Defines the API for running the callback at evaluation boundaries.

    Args:
      params: Sharded model parameters from the trainer (`eval_params` for eval
        callbacks; training `self._params` for diagnostic callbacks).
      batch_stats: Sharded batch_stats from the trainer.
      optimizer_state: Sharded optimizer state from the trainer.
      global_step: Current training step.

    Returns:
      A dictionary of scalar metrics. Existing metric keys returned by
      `trainer_utils.eval_metrics` are forbidden (for example, including
      `'train/ce_loss'` causes the trainer to raise a `ValueError`).
    """
    raise NotImplementedError('Subclasses must implement run_eval().')
