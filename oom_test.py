import os
# os.environ["ITEX_ENABLE_NEXTPLUGGABLE_DEVICE"] = "0"
import tensorflow as tf
# tf.config.set_visible_devices([], 'XPU')   # hide the Intel GPU
# print(tf.config.get_visible_devices())     # should list only the CPU
import intel_extension_for_tensorflow as itex
print("TF:", tf.__version__, "| ITEX:", itex.__version__)
print("Devices:", tf.config.list_physical_devices())
from tensorflow import keras
from keras.metrics  import F1Score
from pathlib import Path
import numpy as np
import pickle
import math

# Set the random seeds for reproducibility
SEED = 42
keras.utils.set_random_seed(SEED)               # Python, NumPy and TF
tf.config.experimental.enable_op_determinism()

output_dir = 'Final_Split'

# Set image dimensions
BATCH_SIZE = 64
IMG_DIM = 100

def augment(data, seed):
    image, label = data
    s = tf.random.experimental.stateless_split(seed, 6)
    if tf.random.stateless_uniform([], s[0]) < 0.3:
        image = tf.image.flip_left_right(image)
    k = tf.random.stateless_uniform([], s[1], minval=0, maxval=4, dtype=tf.int32)
    image = tf.image.rot90(image, k=k)
    image = tf.image.stateless_random_brightness(image, 0.1, s[2])
    image = tf.image.stateless_random_contrast(image, 0.95, 1.05, s[3])
    image = tf.image.stateless_random_saturation(image, 0.95, 1.05, s[4])
    image = tf.image.stateless_random_hue(image, 0.05, s[5])
    return tf.clip_by_value(image, 0.0, 1.0), label

loss = 'categorical'
# Load data from the split directories
train_dataset = keras.utils.image_dataset_from_directory(
    f'{output_dir}/train',
    image_size=(IMG_DIM, IMG_DIM),
    label_mode=loss,
    batch_size = None,
    shuffle = True,
    seed = SEED
)

val_dataset = keras.utils.image_dataset_from_directory(
    f'{output_dir}/val',
    image_size=(IMG_DIM, IMG_DIM),
    batch_size=BATCH_SIZE,
    label_mode=loss,
    shuffle = False
)
test_dataset = keras.utils.image_dataset_from_directory(
    f'{output_dir}/test',
    image_size=(IMG_DIM, IMG_DIM),
    batch_size=BATCH_SIZE,
    label_mode=loss,
    shuffle = False
)

def to_uint8(image, label):
    return tf.cast(tf.round(image), tf.uint8), label

def to_float(image, label):
    return tf.cast(image, tf.float32) / 255.0, label

seeds = tf.data.Dataset.random(seed=SEED, rerandomize_each_iteration=True).batch(2)

train_images = (
    train_dataset
    .map(to_uint8, num_parallel_calls=tf.data.AUTOTUNE)
    .cache()                                       # Reads from disk ONCE (epoch 1), then stays in RAM
    .shuffle(train_dataset.cardinality(), seed=SEED)
    .map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
)

train_dataset_tf = (
    tf.data.Dataset.zip((train_images, seeds))     # pairs each image with its own seed
    .map(augment, num_parallel_calls=tf.data.AUTOTUNE)   # Runs fresh augmentation every epoch
    .batch(BATCH_SIZE)
    .prefetch(tf.data.AUTOTUNE)                    # Overlaps CPU prep with GPU training
)


def generate_val_data(dataset):
    return (dataset
            .map(to_uint8, num_parallel_calls=tf.data.AUTOTUNE)
            .cache()
            .map(to_float, num_parallel_calls=tf.data.AUTOTUNE)
            .prefetch(tf.data.AUTOTUNE))

val_dataset_tf = generate_val_data(val_dataset)
test_dataset_tf = generate_val_data(test_dataset)

EPOCHS = 150
hypermodel_dir = "hyper_microdspnet"
project_name = "tune_hypermodel"
dir = Path(f"saved/Epochs_{EPOCHS}")
bpath = Path("benchmarks")
bpath.mkdir(exist_ok=True)
model_file = "micro_dsp_net.keras"
history_file = "history.pkl" 

MIN_LR = 1e-6
BASE_LR = 0.0010135312331840396


def cosine_annealing(epoch):
    return MIN_LR + 0.5 * (BASE_LR - MIN_LR) * (1 + math.cos(math.pi * epoch / EPOCHS))

cosine_lr = keras.callbacks.LearningRateScheduler(cosine_annealing, verbose=0)

# Checking the class indices manually
NUM_CLASSES = len(train_dataset.class_names)
class_indices = {name: i for i, name in enumerate(train_dataset.class_names)}
print("Class indices: ", class_indices, "\nClass counts: ", NUM_CLASSES)

# import numpy as np
# from tensorflow.python.framework import ops
# from tensorflow.python.framework import graph_util
# from tensorflow.python.profiler.internal.flops_registry import (
#     _reduction_op_flops,
#     _binary_per_element_op_flops,
# )


# @ops.RegisterStatistics("FusedBatchNormV3", "flops")
# def _flops_fused_batch_norm_v3(graph, node):
#     """inference is only supportted"""
#     in_shape = graph_util.tensor_shape_from_node_def_name(graph, node.input[0])
#     in_shape.assert_is_fully_defined()
#     mean_shape = graph_util.tensor_shape_from_node_def_name(graph, node.input[3])
#     mean_shape.assert_is_fully_defined()
#     variance_shape = graph_util.tensor_shape_from_node_def_name(graph, node.input[4])
#     variance_shape.assert_is_fully_defined()

#     if node.attr["is_training"].b is True:
#         raise ValueError("Only supports inference mode")

#     num_flops = (
#         2 * in_shape.num_elements()
#         + 5 * variance_shape.num_elements()
#         + mean_shape.num_elements()
#     )
#     return ops.OpStats("flops", num_flops)


# @ops.RegisterStatistics("Max", "flops")
# def _flops_max(graph, node):
#     """inference is supportted"""
#     # reduction - comparison, no finalization
#     return _reduction_op_flops(graph, node, reduce_flops=1, finalize_flops=0)


# @ops.RegisterStatistics("AddV2", "flops")
# def _flops_add(graph, node):
#     """inference is supportted"""
#     return _binary_per_element_op_flops(graph, node)

from typing import Optional, Union
import tensorflow as tf
from tensorflow.python.framework.convert_to_constants import (
    convert_variables_to_constants_v2_as_graph,
)

from tensorflow.keras import Sequential, Model

# import keras_flops.flops_registory


def get_flops(model: Union[Model, Sequential], batch_size: Optional[int] = None) -> int:
    """
    Calculate FLOPS for tf.keras.Model or tf.keras.Sequential .
    Ignore operations used in only training mode such as Initialization.
    Use tf.profiler of tensorflow v1 api.
    """
    if not isinstance(model, (Sequential, Model)):
        raise KeyError(
            "model arguments must be tf.keras.Model or tf.keras.Sequential instanse"
        )

    if batch_size is None:
        batch_size = 1

    # convert tf.keras model into frozen graph to count FLOPS about operations used at inference
    # FLOPS depends on batch size
    inputs = [
        tf.TensorSpec([batch_size] + inp.shape[1:], inp.dtype) for inp in model.inputs
    ]
    real_model = tf.function(model).get_concrete_function(inputs)
    frozen_func, _ = convert_variables_to_constants_v2_as_graph(real_model)

    # Calculate FLOPS with tf.profiler
    run_meta = tf.compat.v1.RunMetadata()
    opts = tf.compat.v1.profiler.ProfileOptionBuilder.float_operation()
    flops = tf.compat.v1.profiler.profile(
        graph=frozen_func.graph, run_meta=run_meta, cmd="scope", options=opts
    )
    # print(frozen_func.graph.get_operations())
    # TODO: show each FLOPS
    return flops.total_float_ops


from keras.applications.mobilenet_v2 import MobileNetV2

mobilenet = None # clearing to avoid errors

mobilenet_v2 = keras.Sequential([
        keras.layers.Input((IMG_DIM, IMG_DIM, 3)),
        keras.layers.Rescaling(scale=2.0, offset=-1.0),
        MobileNetV2(
                    input_shape=(IMG_DIM, IMG_DIM, 3), 
                    weights=None, 
                    classes=NUM_CLASSES, 
    )
])

mobilenet_v2.compile(
        loss=keras.losses.categorical_crossentropy,
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        metrics=['accuracy', F1Score(average="macro")],
)

mobilenet_v2.summary()

flops = get_flops(mobilenet_v2)
print(f"FLOPs: {flops / 1e6:.3f} MFLOPs")

mobilenet_v2.fit(
              train_dataset_tf, 
              validation_data=val_dataset_tf, 
              epochs=EPOCHS, 
              callbacks=[cosine_lr]
)