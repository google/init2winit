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

"""Standard trainer for the init2winit project."""

from init2winit.dataset_lib import data_utils
from init2winit.trainer_lib import base_trainer
from init2winit.trainer_lib import trainer_utils
import jax

NamedSharding = jax.NamedSharding
P = jax.P


def _get_param_key(path, leaf):
  """Returns a `(dict_path, shape)` key for matching optimizer leaves to params.

  Optax state trees wrap parameter-shaped state dicts (such as `mu` and `nu` in
  Adam/NAdamW) inside outer tuples (`SequenceKey`) and namedtuples
  (`GetAttrKey`), while preserving the inner parameter `DictKey` path.
  `optax.partition` / `optax.multi_transform` also wraps sub-optimizer states in
  `PartitionState(inner_states={group: state})`, whose group `DictKey` must be
  skipped so partitioned states still match their parameter shardings.
  Matching both the `DictKey` path and tensor shape ensures that
  coordinate-aligned state tensors inherit the parameter's `NamedSharding`,
  while factored, reduced, or scalar state leaves at the same parameter key path
  (such as 1D row/column factors in Adafactor or block preconditioners) fall
  back to replicated sharding instead of failing rank or axis-divisibility
  checks.

  Args:
    path: The JAX pytree key path for the leaf node.
    leaf: The pytree leaf value.

  Returns:
    A tuple `(dict_path, shape)` of `DictKey` entries and the leaf's shape.
  """
  dict_keys = []
  for i, k in enumerate(path):
    prev = path[i - 1] if i > 0 else None
    is_partition_group_key = (
        isinstance(prev, jax.tree_util.GetAttrKey)
        and prev.name == 'inner_states'
    )
    if isinstance(k, jax.tree_util.DictKey) and not is_partition_group_key:
      dict_keys.append(k)
  return (tuple(dict_keys), getattr(leaf, 'shape', None))


def get_optimizer_state_sharding(
    unreplicated_params,
    params_sharding,
    unreplicated_optimizer_state,
    mesh,
):
  """Computes NamedShardings for optimizer state matching parameter shardings.

  Optimizer-state leaves matching a non-replicated parameter leaf's key path and
  shape inherit that parameter's sharding. `CpuOffloaded` leaves map to `None`,
  already-sharded `jax.Array` leaves retain their existing `NamedSharding`, and
  all other leaves fall back to replicated sharding across `mesh`.

  Args:
    unreplicated_params: Unreplicated model parameter pytree.
    params_sharding: Pytree of shardings matching `unreplicated_params`.
    unreplicated_optimizer_state: Unreplicated optimizer state pytree.
    mesh: Target JAX device mesh.

  Returns:
    A pytree of shardings with the same structure as
    `unreplicated_optimizer_state`.
  """
  replicated_sharding = NamedSharding(mesh, P())
  sharded_param_by_key = {}
  param_leaves_with_path, _ = jax.tree_util.tree_flatten_with_path(
      unreplicated_params
  )
  sharding_leaves = jax.tree_util.tree_leaves(params_sharding)
  for (param_path, param_leaf), p_sharding in zip(
      param_leaves_with_path, sharding_leaves
  ):
    if isinstance(p_sharding, NamedSharding) and p_sharding.spec != P():
      sharded_param_by_key[_get_param_key(param_path, param_leaf)] = p_sharding

  def _get_sharding(opt_path, x):
    """Returns the sharding for the given pytree node."""
    if isinstance(x, data_utils.CpuOffloaded):
      return None
    if isinstance(x, jax.Array) and isinstance(x.sharding, NamedSharding):
      return x.sharding
    return sharded_param_by_key.get(
        _get_param_key(opt_path, x), replicated_sharding
    )

  return jax.tree_util.tree_map_with_path(
      _get_sharding,
      unreplicated_optimizer_state,
  )


class Trainer(base_trainer.BaseTrainer):
  """Default trainer."""

  def update(
      self,
      batch,
      rng,
      metrics_state,
      training_cost,
      *,
      compute_norms: bool = True,
  ):
    """Single step of the training loop.

    Uses the training algorithm's update_params function to get the updated
    optimizer state, params, and batch stats.
    Note this method is also responsible for updating the private _global_step
    attribute of the Trainer.

    Args:
      batch: the per-device batch of data to process.
      rng: the RNG used for calling the model. `step` and `local_device_index`
        will be folded into this to produce a unique per-device, per-step RNG.
      metrics_state: the current metrics state.
      training_cost: the current training cost.
      compute_norms: whether to compute `grad_norm` and `update_norm` for
        logging/reporting on this step.

    Returns:
      A tuple containing:
        new_optimizer_state: Pytree of optimizer state.
        new_params: Pytree of model parameters.
        new_model_state: Pytree of model state.
        new_metrics_state: The updated metrics state.
        new_sum_train_cost: The accumulated training cost.
    """
    # `jax.random.split` is very slow outside the train step, so instead we do a
    # `jax.random.fold_in` here.
    # The RNG is already sharded per-device, so each device has a scalar
    # PRNGKey.
    step = self._global_step
    rng = jax.random.fold_in(rng, step)

    new_optimizer_state, new_params, new_batch_stats, cost_value, grad = (
        self.training_algorithm.update_params(
            params=self._params,
            model_state=self._batch_stats,
            optimizer_state=self._optimizer_state,
            batch=batch,
            global_step=step,
            rng=rng,
            compute_norms=compute_norms,
            return_grad=metrics_state is not None,
        )
    )

    new_metrics_state = None
    if metrics_state is not None:
      new_metrics_state = self._metrics_update_fn(  # pyrefly: ignore[not-callable]
          metrics_state,
          step,
          cost_value,
          grad,
          self._params,
          new_params,
          new_optimizer_state,
          new_batch_stats,
      )

    new_sum_train_cost = training_cost + cost_value
    self._global_step += 1
    return (
        new_optimizer_state,
        new_params,
        new_batch_stats,
        new_metrics_state,
        new_sum_train_cost,
    )

  def shard(
      self,
      unreplicated_params,
      unreplicated_optimizer_state,
      unreplicated_batch_stats,
      unreplicated_metrics_state,
  ):
    """Shards the training state pytrees and returns the sharded pytrees."""
    params_sharding = self._model.get_sharding(unreplicated_params, self._mesh)

    _, params = data_utils.shard_pytree(
        unreplicated_params, self._mesh, params_sharding
    )

    optimizer_state_sharding = get_optimizer_state_sharding(
        unreplicated_params,
        params_sharding,
        unreplicated_optimizer_state,
        self._mesh,
    )

    _, optimizer_state = data_utils.shard_pytree(
        unreplicated_optimizer_state, self._mesh, optimizer_state_sharding
    )

    batch_stats_sharding, batch_stats = data_utils.shard_pytree(
        unreplicated_batch_stats, self._mesh
    )
    metrics_state_sharding, metrics_state = data_utils.shard_pytree(
        unreplicated_metrics_state, self._mesh
    )

    return (
        params,
        params_sharding,
        optimizer_state,
        optimizer_state_sharding,
        batch_stats,
        batch_stats_sharding,
        metrics_state,
        metrics_state_sharding,
    )

  def finalize_batch_fn(self, batch):
    """Finalize the batch by making a global array out of the shards."""

    return trainer_utils.make_finalize_batch_fn(self._mesh)(batch)

  def get_params(self):
    """Returns the model parameters."""
    return self._params
