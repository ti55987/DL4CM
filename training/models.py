import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from tensorflow.keras.layers import (
    Dense,
    Dropout,
    Bidirectional,
    GRU,
)
from tensorflow.keras.optimizers import Adam

# Runs when this module is imported, so any notebook or script that imports it
# gets reproducible weight initialization and op-level determinism. Determinism
# can make training slower on some hardware.
tf.keras.utils.set_random_seed(11)
tf.config.experimental.enable_op_determinism()

RNN = GRU


def create_gru_model(
    feature_dim: int,
    output_dims: int,
    units: int = 70,
    dropout: float = 0.2,
    dropout1: float = 0.2,
    dropout2: float = 0.1,
    output_activation: str = "linear",
):
    """Build a GRU network that maps a whole sequence to one output vector.

    Architecture: GRU (last state only) -> dropout -> dense (units / 2, ReLU)
    -> dropout -> dense (units / 4, ReLU) -> dropout -> dense output.

    Args:
        feature_dim: Number of input features per trial.
        output_dims: Size of the output vector.
        units: Number of GRU units.
        dropout: Dropout rate after the GRU.
        dropout1: Dropout rate after the first dense layer.
        dropout2: Dropout rate after the second dense layer.
        output_activation: Activation of the output layer, for example
            ``"linear"`` for regression or ``"softmax"`` for classification.

    Returns:
        An uncompiled ``keras.Model``. It takes an input of shape
        ``(batch, time, feature_dim)`` and returns ``(batch, output_dims)``.
    """
    activation_func = "relu"

    encoder_inputs = layers.Input(shape=(None, feature_dim))
    encoder = GRU(units, return_state=False, return_sequences=False)
    encoder_outputs = encoder(encoder_inputs)
    encoder_outputs = Dropout(dropout)(encoder_outputs)

    # Dense layers
    outputs = Dense(int(units / 2), activation=activation_func)(encoder_outputs)
    outputs = Dropout(dropout1)(outputs)
    outputs = Dense(int(units / 4), activation=activation_func)(outputs)
    outputs = Dropout(dropout2)(outputs)
    outputs = Dense(output_dims, activation=output_activation)(outputs)
    return keras.Model(encoder_inputs, outputs)


def create_lasenet(
    feature_dim: int,
    discrete_output_dim: int,
    continuous_output_dim: int,
    units: int = 70,
    dropout: float = 0.2,
    dropout1: float = 0.2,
    dropout2: float = 0.1,
):
    """Build LaseNet, a bidirectional GRU that infers a latent value per trial.

    Unlike ``create_gru_model``, it keeps the full sequence of GRU outputs, so
    it makes one prediction for every trial. Architecture: bidirectional GRU
    -> dropout -> dense (units / 2, ReLU) -> dropout -> dense (units / 4,
    ReLU) -> dropout -> one or two output heads.

    Args:
        feature_dim: Number of input features per trial.
        discrete_output_dim: Number of classes of the discrete latent. A
            softmax head named ``discrete_latent`` is added when it is above 0.
        continuous_output_dim: Number of continuous latents. A linear head
            named ``continuous_latent`` is added when it is above 0.
        units: Number of GRU units per direction.
        dropout: Dropout rate after the GRU.
        dropout1: Dropout rate after the first dense layer.
        dropout2: Dropout rate after the second dense layer.

    Returns:
        An uncompiled ``keras.Model`` with input shape
        ``(batch, time, feature_dim)`` and one output of shape
        ``(batch, time, dim)`` for each head that was requested.
    """
    activation_func = "relu"
    # Bidirectional
    encoder_inputs = layers.Input(shape=(None, feature_dim))
    encoder = Bidirectional(RNN(units, return_state=True, return_sequences=True))
    encoder_outputs, _, _ = encoder(encoder_inputs)
    encoder_outputs = Dropout(dropout)(encoder_outputs)

    d_outputs_1 = Dense(int(units / 2), activation=activation_func)(encoder_outputs)
    d_outputs_1 = Dropout(dropout1)(d_outputs_1)
    d_outputs_1 = Dense(int(units / 4), activation=activation_func)(d_outputs_1)
    d_outputs_1 = Dropout(dropout2)(d_outputs_1)

    outputs = []
    if discrete_output_dim > 0:
        k_outputs = Dense(
            discrete_output_dim, activation="softmax", name="discrete_latent"
        )(d_outputs_1)
        outputs.append(k_outputs)

    if continuous_output_dim > 0:
        linear_outputs = Dense(
            continuous_output_dim, activation="linear", name="continuous_latent"
        )(d_outputs_1)
        outputs.append(linear_outputs)

    return keras.Model(inputs=encoder_inputs, outputs=outputs)


def get_model_for_parameter_estimation(params):
    """Build and compile a GRU regressor for parameter estimation.

    Args:
        params: Dict with the keys ``feature_dim``, ``output_dims`` (number
            of parameters to estimate), ``units``, ``dropout``, ``dropout1``,
            ``dropout2`` and ``learning_rate``.

    Returns:
        A ``keras.Model`` compiled with the Adam optimizer and the MSE loss.
    """
    model = create_gru_model(
        params["feature_dim"],
        params["output_dims"],
        params["units"],
        params["dropout"],
        params["dropout1"],
        params["dropout2"],
    )
    optimizer = Adam(learning_rate=params["learning_rate"])
    model.compile(
        loss="mse",
        optimizer=optimizer,
    )
    return model

def get_model_for_model_identification(params):
    """Build and compile a GRU classifier for model identification.

    Args:
        params: Dict with the keys ``feature_dim``, ``output_dims`` (number
            of candidate models), ``units``, ``dropout``, ``dropout1``,
            ``dropout2`` and ``learning_rate``.

    Returns:
        A ``keras.Model`` with a softmax output, compiled with the Adam
        optimizer, categorical cross-entropy loss and accuracy as a metric.
        Labels must be one-hot encoded.
    """
    model = create_gru_model(
        params["feature_dim"],
        params["output_dims"],
        params["units"],
        params["dropout"],
        params["dropout1"],
        params["dropout2"],
        output_activation="softmax",
    )
    optimizer = Adam(learning_rate=params["learning_rate"])
    model.compile(
        loss="categorical_crossentropy",
        optimizer=optimizer,
        metrics=["accuracy"],
    )
    return model

def get_lasenet_for_continuous_output(params):
    """Build and compile LaseNet to predict continuous trial-wise latents.

    Args:
        params: Dict with the keys ``feature_dim``, ``discrete_output_dim``,
            ``continuous_output_dim``, ``units``, ``dropout``, ``dropout1``,
            ``dropout2`` and ``learning_rate``.

    Returns:
        A ``keras.Model`` compiled with the Adam optimizer. Only the
        ``continuous_latent`` output has a loss (MSE). If
        ``discrete_output_dim`` is above 0, the discrete head is built but is
        not trained by this compile step.
    """
    lasenet = create_lasenet(
        params["feature_dim"],
        params["discrete_output_dim"],
        params["continuous_output_dim"],
        params["units"],
        params["dropout"],
        params["dropout1"],
        params["dropout2"],
    )
    optimizer = Adam(learning_rate=params["learning_rate"])
    lasenet.compile(
        loss={
            "continuous_latent": "mse",
        },
        loss_weights={"continuous_latent": 1},
        optimizer=optimizer,
    )
    return lasenet
