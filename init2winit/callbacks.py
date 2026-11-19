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

"""Registry for evaluation and diagnostic callbacks."""

from init2winit import gradient_statistics_callback
from init2winit.mt_eval import mt_callback

_EVAL_CALLBACKS = {
    'mt': mt_callback.MTEvaluationCallback,
}

_DIAGNOSTIC_CALLBACKS = {
    'gradient_statistics': (
        gradient_statistics_callback.GradientStatisticsCallback
    ),
}

# TODO(khaledahmed): Remove deprecated aliases once downstream callers migrate
# to register_eval_callbacks and get_eval_callback.
_ALL_CALLBACKS = _EVAL_CALLBACKS


def _register_callbacks(
    target_registry,
    conflicting_registry,
    callback_dict,
    target_kind,
    conflicting_kind,
):
  """Registers callbacks in `target_registry` after checking conflicts."""
  conflicts = sorted(set(callback_dict) & set(conflicting_registry))
  if conflicts:
    raise ValueError(
        f'Cannot register {target_kind} callback(s) that conflict with'
        f' {conflicting_kind} callbacks: {conflicts}'
    )
  target_registry.update(callback_dict)


def register_eval_callbacks(callback_dict):
  """Registers evaluation callbacks.

  Args:
    callback_dict: Mapping from eval callback name to callback builder class.

  Raises:
    ValueError: If any callback name is already registered as a diagnostic
      callback.
  """
  _register_callbacks(
      _EVAL_CALLBACKS,
      _DIAGNOSTIC_CALLBACKS,
      callback_dict,
      'eval',
      'diagnostic',
  )


def register_diagnostic_callbacks(callback_dict):
  """Registers diagnostic callbacks.

  Args:
    callback_dict: Mapping from diagnostic callback name to callback builder
      class.

  Raises:
    ValueError: If any callback name is already registered as an eval callback.
  """
  _register_callbacks(
      _DIAGNOSTIC_CALLBACKS,
      _EVAL_CALLBACKS,
      callback_dict,
      'diagnostic',
      'eval',
  )


def get_callback(callback_name):
  """Deprecated alias for `get_eval_callback` / `get_diagnostic_callback`."""
  if callback_name in _DIAGNOSTIC_CALLBACKS:
    return _DIAGNOSTIC_CALLBACKS[callback_name]
  return get_eval_callback(callback_name)


def get_eval_callback(callback_name):
  """Returns the eval callback builder for `callback_name`.

  Eval callbacks score the evaluated model and receive `eval_params`
  (EMA/averaged params when `eval_use_ema=True`).

  Args:
    callback_name: (str) e.g. 'mt'.

  Returns:
    Callback builder class.

  Raises:
    ValueError: If `callback_name` is unrecognized or is a diagnostic callback.
  """
  if callback_name in _EVAL_CALLBACKS:
    return _EVAL_CALLBACKS[callback_name]
  if callback_name in _DIAGNOSTIC_CALLBACKS:
    raise ValueError(
        f'Callback {callback_name!r} is a diagnostic callback and must be'
        ' configured via diagnostic_callback_configs, not callback_configs.'
    )
  raise ValueError(f'Unrecognized eval callback name: {callback_name!r}')


def get_diagnostic_callback(callback_name):
  """Returns the diagnostic callback builder for `callback_name`.

  Diagnostic callbacks inspect training state at eval boundaries and always
  receive training `params` (`self._params`).

  Args:
    callback_name: (str) e.g. 'gradient_statistics'.

  Returns:
    Callback builder class.

  Raises:
    ValueError: If `callback_name` is unrecognized or is an eval callback.
  """
  if callback_name in _DIAGNOSTIC_CALLBACKS:
    return _DIAGNOSTIC_CALLBACKS[callback_name]
  if callback_name in _EVAL_CALLBACKS:
    raise ValueError(
        f'Callback {callback_name!r} is an eval callback and must be configured'
        ' via callback_configs, not diagnostic_callback_configs.'
    )
  raise ValueError(f'Unrecognized diagnostic callback name: {callback_name!r}')
