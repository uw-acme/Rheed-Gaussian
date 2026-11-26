"""Train the Gaussian-fitting QKeras model on synthetic RHEED spot crops.

Script version of ``Generated_Flow.ipynb`` (everything upstream of the hls4ml
conversion). All constants live in a YAML config file:

    python train_synthetic.py configs/synthetic.yaml

Pipeline:
    1. Generate train / validation / test sets of single rotated 2D-Gaussian
       crops and their normalized 7-parameter labels.
    2. Build (or load) the quantized ``gaussian`` model, which predicts the
       normalized parameters [cx, cy, sx, sy, sin2t, cos2t, intensity].
    3. Train it self-supervised: a fixed reconstruction layer renders the
       predicted parameters back into an image, and a weighted MSE compares it
       to the input. Early stopping and LR reduction as in the notebook.
    4. Save the parameter model, the config used, the training history and a
       few image / true / predicted reconstruction plots.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import yaml
from tqdm import tqdm

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from normalize import crop_stats, get_mode, normalize, to_pixels  # noqa: E402

NUM_PARAMS = 7  # [cx, cy, sx, sy, sin2t, cos2t, intensity]


# ============================================================================
# Config
# ============================================================================


def parse_angle(value) -> float:
    """Accept a number or a string like ``pi``, ``pi/2`` or ``2*pi``."""
    if isinstance(value, str):
        return float(eval(value, {"__builtins__": {}}, {"pi": np.pi}))
    return float(value)


def load_config(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    g = cfg["gaussian"]
    g["min_theta"] = parse_angle(g["min_theta"])
    g["max_theta"] = parse_angle(g["max_theta"])
    g.setdefault("noise_mean", 0.0)

    if len(cfg["params"]["scaling"]) != NUM_PARAMS:
        raise ValueError(f"params.scaling must have {NUM_PARAMS} entries")

    m = cfg["model"]
    if len(m["conv_filters"]) != len(m["pool_sizes"]):
        raise ValueError("model.conv_filters and model.pool_sizes must have the same length")

    return cfg


# ============================================================================
# Synthetic data generation
# ============================================================================


class SyntheticGenerator:
    """Generates crops containing one rotated 2D Gaussian (plus an optional half-normal noise
    floor, gaussian.noise_mean) and the Gaussian's parameters (the noise is not a parameter)."""

    def __init__(self, cfg: dict, rng: np.random.Generator):
        self.rng = rng
        self.image_x = cfg["image"]["x"]
        self.image_y = cfg["image"]["y"]
        self.g = cfg["gaussian"]
        self.scaling = np.array(cfg["params"]["scaling"], dtype=np.float32)
        self.mode = get_mode(cfg)

        # Pixel grid reused by every gaussian_gen call
        self.X, self.Y = np.meshgrid(np.arange(self.image_x), np.arange(self.image_y))

    def gaussian_gen(
        self, center_x: float, center_y: float, std_x: float, std_y: float, theta: float
    ) -> np.ndarray:
        cos_theta_sqrd = np.cos(theta) ** 2
        sin_theta_sqrd = np.sin(theta) ** 2
        sin_cos_theta = np.sin(theta) * np.cos(theta)

        std_x_sqrd = std_x**2
        std_y_sqrd = std_y**2

        a = cos_theta_sqrd / (2 * std_x_sqrd) + sin_theta_sqrd / (2 * std_y_sqrd)
        b = -sin_cos_theta / (2 * std_x_sqrd) + sin_cos_theta / (2 * std_y_sqrd)
        c = sin_theta_sqrd / (2 * std_x_sqrd) + cos_theta_sqrd / (2 * std_y_sqrd)

        X, Y = self.X, self.Y
        gaussian = np.exp(
            -(
                a * (X - center_x) ** 2
                + 2 * b * (X - center_x) * (Y - center_y)
                + c * (Y - center_y) ** 2
            )
        )
        return np.expand_dims(gaussian, -1)

    def img_gen(self) -> tuple[np.ndarray, np.ndarray]:
        g, rng = self.g, self.rng

        center_x = self.image_x / 2 + rng.uniform(g["min_offset_x"], g["max_offset_x"])
        center_y = self.image_y / 2 + rng.uniform(g["min_offset_y"], g["max_offset_y"])

        std_x = rng.uniform(g["min_std_x"], g["max_std_x"])
        std_y = rng.uniform(g["min_std_y"], g["max_std_y"])
        theta = rng.uniform(g["min_theta"], g["max_theta"])

        intensity = g["min_intensity"] + rng.random() * (
            g["max_intensity"] - g["min_intensity"]
        )

        gaussian = self.gaussian_gen(center_x, center_y, std_x, std_y, theta) * intensity
        if g["noise_mean"] > 0:
            # Half-normal noise floor, as Rheed-Eval/synthesize_ood.py adds to its frames:
            # |N(0, 1)| per pixel, scaled to mean noise_mean (relative to a unit-amplitude spot)
            noise = np.abs(rng.normal(0.0, 1.0, gaussian.shape))
            gaussian = gaussian + noise * (g["noise_mean"] / noise.mean())

        # Convert to 8 bit int (clipped: a bright spot plus the noise tail can exceed 1)
        gaussian = np.clip(gaussian * 255, 0, 255).astype(np.uint8)

        params = np.array(
            [
                center_x,
                center_y,
                std_x,
                std_y,
                np.sin(2 * theta),
                np.cos(2 * theta),
                intensity,
            ]
        )
        return gaussian, params

    def gen_data(self, num_images: int, desc: str = "") -> tuple[np.ndarray, np.ndarray]:
        img_arr = np.empty((num_images, self.image_y, self.image_x, 1), dtype=np.float32)
        label_arr = np.empty((num_images, NUM_PARAMS), dtype=np.float32)

        for i in tqdm(range(num_images), desc=desc):
            img, params = self.img_gen()
            img_arr[i] = img.astype(np.float32)
            label_arr[i] = params.astype(np.float32)

        if self.mode == "minmax":
            # Per-crop min-max, as the hardware pre_gaus_normalizer. The spot amplitude in
            # normalized units is (intensity * 255) / (max - min); the noise floor and the
            # min offset are background, not part of the Gaussian.
            _, rng = crop_stats(to_pixels(img_arr))
            label_arr[:, 6] = label_arr[:, 6] * 255.0 / np.maximum(rng, 1)
            img_arr = normalize(img_arr, self.mode)
        else:
            img_arr /= 256.0  # legacy: values in [0, 1), no background subtraction
        label_arr /= self.scaling  # Normalize with scaling array

        print(f"[{desc} Images Shape]: {img_arr.shape}")
        print(f"[{desc} Labels Shape]: {label_arr.shape}")

        return img_arr, label_arr


# ============================================================================
# Model / loss
# ============================================================================


def setup_tensorflow(seed: int):
    import tensorflow as tf

    tf.random.set_seed(seed)

    gpus = tf.config.list_physical_devices("GPU")
    if gpus:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        print(f"[Device]: GPU ({len(gpus)} found, CUDA build: {tf.test.is_built_with_cuda()})")
    else:
        print("[Device]: CPU (no CUDA GPU visible to TensorFlow)")

    return tf


def build_model(cfg: dict):
    from tensorflow.keras.layers import (
        Activation,
        BatchNormalization,
        Concatenate,
        Dense,
        Flatten,
        Input,
        MaxPool2D,
    )
    from tensorflow.keras.models import Model
    from qkeras import QActivation, QConv2D
    from qkeras.quantizers import quantized_bits, quantized_relu

    m = cfg["model"]
    total_bits, integer_bits = m["total_bits"], m["integer_bits"]

    w_quant = quantized_bits(
        total_bits, integer_bits, symmetric=False, keep_negative=True, alpha=1
    )
    relu_quant = quantized_relu(total_bits, integer_bits)

    input_layer = Input(shape=(cfg["image"]["y"], cfg["image"]["x"], 1), name="InputLayer")

    x = input_layer
    for filters, pool_size in zip(m["conv_filters"], m["pool_sizes"]):
        x = QConv2D(
            filters=filters,
            kernel_size=3,
            strides=1,
            padding="valid",
            kernel_quantizer=w_quant,
            kernel_initializer="lecun_uniform",
        )(x)
        x = BatchNormalization(axis=-1, momentum=0.99, epsilon=1e-03)(x)
        x = QActivation(relu_quant)(x)
        x = MaxPool2D(pool_size=pool_size, strides=pool_size)(x)

    if min(x.shape[1:3]) < 1:
        raise ValueError(
            f"Feature map collapsed to {tuple(x.shape[1:3])}; reduce model.pool_sizes "
            "or the number of conv blocks for this image size."
        )

    x = Flatten(name="flatten")(x)
    x = Dense(units=m["dense_units"], activation="relu")(x)

    # Split head to constrain outputs
    x_center = Activation("sigmoid")(Dense(2)(x))
    x_std = Activation("softplus")(Dense(2)(x))
    x_theta = Activation("tanh")(Dense(2)(x))
    x_intensity = Activation("sigmoid")(Dense(1)(x))

    x_p1 = Concatenate(axis=-1, name="params_2")([x_center, x_std])
    x_p2 = Concatenate(axis=-1, name="params_3")([x_theta, x_intensity])
    x_params = Concatenate(axis=-1, name="params")([x_p1, x_p2])  # 7-dim

    return Model(inputs=input_layer, outputs=x_params, name=m["name"])


def make_gaussian_gen_tf(cfg: dict):
    """Return a TF function rendering normalized parameters into images."""
    import tensorflow as tf

    scaling_tf = tf.constant(cfg["params"]["scaling"], dtype=tf.float32)
    X_mesh_tf, Y_mesh_tf = tf.meshgrid(
        tf.range(cfg["image"]["x"], dtype=tf.float32),
        tf.range(cfg["image"]["y"], dtype=tf.float32),
    )
    X_mesh_tf = X_mesh_tf[tf.newaxis, :, :, tf.newaxis]
    Y_mesh_tf = Y_mesh_tf[tf.newaxis, :, :, tf.newaxis]

    def gaussian_gen_tf(params_norm):
        # params_norm ordering: [cx, cy, sx, sy, sin2t, cos2t, intensity]
        params = params_norm * scaling_tf
        cx = tf.reshape(params[:, 0], (-1, 1, 1, 1))
        cy = tf.reshape(params[:, 1], (-1, 1, 1, 1))
        sx = tf.reshape(params[:, 2], (-1, 1, 1, 1))
        sy = tf.reshape(params[:, 3], (-1, 1, 1, 1))
        s2t = tf.reshape(params[:, 4], (-1, 1, 1, 1))
        c2t = tf.reshape(params[:, 5], (-1, 1, 1, 1))
        ity = tf.reshape(params[:, 6], (-1, 1, 1, 1))

        norm = tf.sqrt(tf.square(s2t) + tf.square(c2t) + 1e-6)
        s2t = s2t / norm
        c2t = c2t / norm

        cos_sqr = 0.5 * (1.0 + c2t)
        sin_sqr = 0.5 * (1.0 - c2t)
        sin_cos = 0.5 * s2t

        std_x_sqrd = tf.square(sx) + 1e-6
        std_y_sqrd = tf.square(sy) + 1e-6

        a = cos_sqr / (2.0 * std_x_sqrd) + sin_sqr / (2.0 * std_y_sqrd)
        b = -sin_cos / (2.0 * std_x_sqrd) + sin_cos / (2.0 * std_y_sqrd)
        c = sin_sqr / (2.0 * std_x_sqrd) + cos_sqr / (2.0 * std_y_sqrd)

        dx = X_mesh_tf - cx
        dy = Y_mesh_tf - cy
        return ity * tf.exp(-(a * tf.square(dx) + 2.0 * b * dx * dy + c * tf.square(dy)))

    return gaussian_gen_tf


def make_training_model(model, gaussian_gen_tf):
    """Wrap the parameter model with the fixed reconstruction layer."""
    import tensorflow as tf
    from tensorflow.keras.models import Model

    x_reconstruction = tf.keras.layers.Lambda(gaussian_gen_tf, name="reconstruction")(
        model.output
    )
    return Model(inputs=model.input, outputs=x_reconstruction, name=f"{model.name}_training")


def make_recon_loss(bg_weight: float, peak_norm: float = 0.0, peak_floor: float = 0.0):
    """Weighted reconstruction MSE, optionally evaluated on peak-normalized images.

    With P = max(peak of y_true, peak_floor) per crop and y' = y / P**peak_norm:
        mean over the batch of  sum over pixels of  (y'_true + bg_weight) * (y'_true - y'_pred)**2
    peak_norm = 0 is the plain weighted MSE, whose value for a given relative error grows as
    peak**3 (bright spots dominate); peak_norm = 1 is the same loss on peak-normalized crops,
    flat in the peak (bg_weight then weights the background relative to the peak). peak_floor
    caps the gain on dim, noisy crops: anything below it is normalized as if its peak were
    peak_floor.
    """
    import tensorflow as tf

    def recon_loss(y_true, y_pred):
        if peak_norm:
            peak = tf.maximum(tf.reduce_max(y_true, axis=[1, 2, 3], keepdims=True), peak_floor)
            scale = peak ** peak_norm
            y_true, y_pred = y_true / scale, y_pred / scale
        W = y_true + bg_weight
        return tf.reduce_mean(tf.reduce_sum(W * tf.square(y_true - y_pred), axis=[1, 2, 3]))

    return recon_loss


def make_losses(cfg: dict):
    """(training loss from cfg["loss"], plain loss with peak_norm 0 for comparable test metrics)."""
    l = cfg["loss"]
    return (
        make_recon_loss(l["bg_weight"], l.get("peak_norm", 0.0), l.get("peak_floor", 0.0)),
        make_recon_loss(l["bg_weight"]),
    )


def load_model(path: str):
    import tensorflow as tf
    from qkeras.utils import _add_supported_quantized_objects

    custom_objects = {}
    _add_supported_quantized_objects(custom_objects)
    print(f"[Load]: {path}")
    # Only the parameter model is saved (uncompiled); the loss lives on the training wrapper.
    return tf.keras.models.load_model(path, custom_objects=custom_objects, compile=False)


# ============================================================================
# Training / evaluation
# ============================================================================


def make_datasets(tf, cfg, train_img, val_img):
    batch_size = cfg["dataset"]["batch_size"]

    # Self-supervised: the target is the input image itself.
    train_dataset = (
        tf.data.Dataset.from_tensor_slices((train_img, train_img))
        .shuffle(len(train_img), reshuffle_each_iteration=True)
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    val_dataset = (
        tf.data.Dataset.from_tensor_slices((val_img, val_img))
        .batch(batch_size)
        .prefetch(tf.data.AUTOTUNE)
    )
    return train_dataset, val_dataset


def add_pruning(tf, model, target: float, begin_epoch: int, end_epoch: int, steps_per_epoch: int):
    """Wrap every conv / dense layer of ``model`` for magnitude pruning
    (tensorflow_model_optimization): the sparsity of each kernel ramps from 0 at begin_epoch to
    ``target`` at end_epoch, one mask update per epoch. The wrappers hold the layers of ``model``
    themselves, so ``model`` ends up with the pruned weights.

    Returns (model to fit, callbacks to fit it with).
    """
    import tensorflow_model_optimization as tfmot

    schedule = tfmot.sparsity.keras.PolynomialDecay(
        initial_sparsity=0.0,
        final_sparsity=target,
        begin_step=begin_epoch * steps_per_epoch,
        end_step=end_epoch * steps_per_epoch,
        frequency=steps_per_epoch,
    )

    def wrap(layer):
        if isinstance(layer, (tf.keras.layers.Conv2D, tf.keras.layers.Dense)):
            return tfmot.sparsity.keras.prune_low_magnitude(layer, pruning_schedule=schedule)
        return layer

    pruned = tf.keras.models.clone_model(model, clone_function=wrap)
    return pruned, [tfmot.sparsity.keras.UpdatePruningStep()]


def finish_pruning(pruned):
    """Apply the final masks to the kept weights and print the resulting sparsity."""
    total = nonzero = 0
    for layer in pruned.layers:
        if not hasattr(layer, "pruning_obj"):
            continue
        layer.pruning_obj.weight_mask_op()
        kernel = layer.layer.kernel.numpy()
        total += kernel.size
        nonzero += int(np.count_nonzero(kernel))
        print(f"[Pruning] {layer.layer.name}: {np.count_nonzero(kernel)} / {kernel.size} weights non-zero")
    print(f"[Pruning] total: {nonzero} / {total} conv and dense weights non-zero "
          f"(sparsity {1 - nonzero / total:.1%})")


def train(tf, cfg, training_model, loss_fn, train_dataset, val_dataset):
    t = cfg["training"]
    p = cfg.get("pruning") or {}
    target = p.get("target_sparsity")  # None: no pruning schedule at all

    fit_model, callbacks = training_model, []
    if target:
        fit_model, callbacks = add_pruning(
            tf, training_model, target, p["begin_epoch"], p["end_epoch"], int(train_dataset.cardinality())
        )

    optimizer = tf.keras.optimizers.Adam(
        learning_rate=t["learning_rate"],
        global_clipnorm=t["global_clipnorm"],
    )
    fit_model.compile(optimizer=optimizer, loss=loss_fn)

    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=t["early_stopping"]["patience"],
        min_delta=t["early_stopping"]["min_delta"],
        restore_best_weights=True,
        verbose=1,
    )
    reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=t["reduce_lr"]["factor"],
        patience=t["reduce_lr"]["patience"],
        min_lr=t["reduce_lr"]["min_lr"],
        verbose=1,
    )

    def fit(**kwargs):
        return fit_model.fit(train_dataset, validation_data=val_dataset, verbose=1, **kwargs)

    if target is None:
        return fit(epochs=t["epochs"], callbacks=[early_stop, reduce_lr])

    # Pruning schedule: the sparsity ramps up until end_epoch, and early stopping and LR reduction
    # only start there, so the weights that are kept are those of a fully pruned model.
    # target_sparsity 0 follows the same schedule without pruning (the control of a sparsity scan).
    end = min(p["end_epoch"], t["epochs"])
    history = fit(epochs=end, callbacks=callbacks)
    late = fit(initial_epoch=end, epochs=t["epochs"], callbacks=callbacks + [early_stop, reduce_lr])
    history.history["lr"] = [t["learning_rate"]] * end
    for key, values in late.history.items():
        history.history[key].extend(values)
    if target:
        finish_pruning(fit_model)
    return history


def save_plots(out_dir: Path, test_img, true_recon, pred_recon, num_examples: int):
    out_dir.mkdir(parents=True, exist_ok=True)
    for i in range(min(num_examples, len(test_img))):
        fig, axes = plt.subplots(1, 3, figsize=(12, 4))
        axes[0].imshow(test_img[i].squeeze(), cmap="viridis", interpolation="none")
        axes[0].set_title("Test Image")
        axes[1].imshow(true_recon[i].squeeze(), cmap="viridis", interpolation="none")
        axes[1].set_title("Label Reconstruction")
        axes[2].imshow(pred_recon[i].squeeze(), cmap="viridis", interpolation="none")
        axes[2].set_title("QK Prediction")
        for ax in axes:
            ax.axis("off")
        fig.tight_layout()
        fig.savefig(out_dir / f"example_{i}.png", dpi=120)
        plt.close(fig)
    print(f"[Plots]: {out_dir}")


# ============================================================================
# Main
# ============================================================================


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("config", help="Path to the YAML config file")
    args = parser.parse_args()

    cfg = load_config(args.config)
    rng = np.random.default_rng(cfg["seed"])

    # ---- Data -----------------------------------------------------------
    gen = SyntheticGenerator(cfg, rng)
    d = cfg["dataset"]
    train_img, _ = gen.gen_data(d["training_size"], desc="Train")
    val_img, _ = gen.gen_data(d["validation_size"], desc="Val")
    test_img, test_label = gen.gen_data(d["test_size"], desc="Test")

    # ---- Model ----------------------------------------------------------
    tf = setup_tensorflow(cfg["seed"])
    loss_fn, plain_loss_fn = make_losses(cfg)
    gaussian_gen_tf = make_gaussian_gen_tf(cfg)

    t = cfg["training"]
    if t.get("load_from"):
        model = load_model(t["load_from"])
    else:
        model = build_model(cfg)
    training_model = make_training_model(model, gaussian_gen_tf)

    # ---- Train ----------------------------------------------------------
    history = None
    if t["train"]:
        train_dataset, val_dataset = make_datasets(tf, cfg, train_img, val_img)
        history = train(tf, cfg, training_model, loss_fn, train_dataset, val_dataset)
    elif not t.get("load_from"):
        print("[Warning]: training.train is false and no training.load_from given; "
              "the model is untrained.")

    model.summary()

    # ---- Test -----------------------------------------------------------
    predictions = model.predict(test_img, batch_size=d["batch_size"])
    print(f"[Test Shape]: {test_label.shape}")
    print(f"[Prediction Shape]: {predictions.shape}")

    pred_recon = gaussian_gen_tf(tf.constant(predictions)).numpy()
    true_recon = gaussian_gen_tf(tf.constant(test_label)).numpy()
    test_loss = float(plain_loss_fn(tf.constant(test_img), tf.constant(pred_recon)).numpy())
    test_loss_train = float(loss_fn(tf.constant(test_img), tf.constant(pred_recon)).numpy())
    print(f"[Test Loss (recon, plain)]: {test_loss:.6f}  [training loss]: {test_loss_train:.6f}")

    # ---- Save -----------------------------------------------------------
    o = cfg["output"]
    model_dir = Path(o["models_dir"]) / o["model_name"]
    if o["save_model"]:
        model_dir.mkdir(parents=True, exist_ok=True)
        model.save(str(model_dir))
        print(f"[Saved Model]: {model_dir}")

        shutil.copy(args.config, model_dir / "config.yaml")
        if history is not None:
            with open(model_dir / "history.json", "w", encoding="utf-8") as f:
                json.dump({k: [float(v) for v in vs] for k, vs in history.history.items()}, f, indent=2)
        with open(model_dir / "test_metrics.json", "w", encoding="utf-8") as f:
            json.dump({"test_loss_recon": test_loss, "test_loss_recon_train": test_loss_train}, f, indent=2)

    if o["num_plot_examples"] > 0:
        plot_dir = (model_dir if o["save_model"] else Path(o["models_dir"])) / "plots"
        save_plots(plot_dir, test_img, true_recon, pred_recon, o["num_plot_examples"])


if __name__ == "__main__":
    main()
