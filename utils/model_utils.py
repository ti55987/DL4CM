import random
import numpy as np
import tensorflow as tf
import os

def set_seed(seed: int = 42) -> None:
  """Seed every random number generator and request deterministic TensorFlow ops.

  Seeds Python, NumPy and TensorFlow, sets the CuDNN determinism environment
  variables, and enables TensorFlow op determinism. Determinism can make
  training slower on some hardware. Setting ``PYTHONHASHSEED`` here only
  affects processes started afterward, not the running interpreter.

  Args:
    seed: The seed to use.
  """
  random.seed(seed)
  np.random.seed(seed)
  tf.random.set_seed(seed)
  tf.experimental.numpy.random.seed(seed)
  # When running on the CuDNN backend, two further options must be set
  os.environ['TF_CUDNN_DETERMINISTIC'] = '1'
  os.environ['TF_DETERMINISTIC_OPS'] = '1'

  tf.keras.utils.set_random_seed(seed)
  tf.config.experimental.enable_op_determinism()
  # Set a fixed value for the hash seed
  os.environ["PYTHONHASHSEED"] = str(seed)
  print(f"Random seed set as {seed}")