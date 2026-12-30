"""Fit the two pre-specified models and evaluate each on the same patient holdout."""
import os
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import cv2
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from sklearn import metrics
from prepare import ROOT, OUT, CLASSES

L = keras.layers


def resize(rgb):
    return cv2.resize(rgb, (128, 128), interpolation=cv2.INTER_AREA)


def load_rgb(path):
    return cv2.cvtColor(cv2.imread(str(ROOT / path)), cv2.COLOR_BGR2RGB)


def augment():
    return keras.Sequential([
        L.RandomFlip("horizontal_and_vertical"), L.RandomRotation(.04),
        L.RandomZoom(.08), L.RandomTranslation(.06, .06)
    ], name="training_augmentation")


def build(optimized):
    inp = keras.Input((128, 128, 3), dtype="uint8")
    x = L.Rescaling(1/255)(inp)
    # Reduce the spatial cost before learning local colour and texture features.
    x = L.AveragePooling2D(2)(x)
    if optimized:
        x = augment()(x)
    for i, filters in enumerate([8, 16, 32]):
        x = L.Conv2D(filters, 3, strides=2 if i == 0 else 1, padding="same",
                     name=f"conv_{i+1}")(x)
        if optimized:
            x = L.BatchNormalization()(x)
        x = L.Activation("relu", name=f"features_{i+1}")(x)
        x = L.MaxPooling2D()(x)
    x = L.GlobalAveragePooling2D()(x)
    x = L.Dense(24, activation="relu")(x)
    if optimized:
        x = L.Dropout(.3)(x)
    logit = L.Dense(1, name="evidence")(x)
    model = keras.Model(inp, L.Activation("sigmoid")(logit))
    model.compile(optimizer=keras.optimizers.Adam(.001), loss="binary_crossentropy",
                  metrics=["accuracy"])
    return model


def batches(frame, training):
    # A disk-backed byte array avoids decoding thousands of PNGs every epoch.
    cache = np.lib.format.open_memmap(OUT / f"{frame.split.iloc[0]}_pixels.npy",
                                      mode="w+", dtype=np.uint8,
                                      shape=(len(frame), 128, 128, 3))
    for i, path in enumerate(frame.path):
        cache[i] = resize(load_rgb(path))
    labels = tf.constant(frame.label.to_numpy(), dtype=tf.float32)
    ds = tf.data.Dataset.from_tensor_slices((tf.range(len(frame)), labels))
    if training:
        ds = ds.shuffle(len(frame), seed=42)
    def read(indices, label):
        img = tf.numpy_function(lambda ids: cache[ids], [indices], tf.uint8)
        img.set_shape((None, 128, 128, 3))
        return img, label
    return ds.batch(32).map(read, num_parallel_calls=2).prefetch(2)


def fit_models(df):
    tr = batches(df[df.split == "train"], True)
    val = batches(df[df.split == "validation"], False)
    for name in ["baseline", "optimized"]:
        keras.utils.set_random_seed(42)
        model = build(name == "optimized")
        model.summary()
        with (OUT / f"{name}_summary.txt").open("w", encoding="utf8") as f:
            model.summary(print_fn=lambda s: print(s, file=f))
        callbacks = [keras.callbacks.EarlyStopping(patience=4, restore_best_weights=True)]
        if name == "optimized":
            callbacks.append(keras.callbacks.ReduceLROnPlateau(patience=2, factor=.5))
        hist = model.fit(tr, validation_data=val, epochs=20, callbacks=callbacks, verbose=2)
        pd.DataFrame(hist.history).to_csv(OUT / f"{name}_history.csv", index=False)
        model.save(OUT / f"{name}.keras")


def evaluate(df):
    test = df[df.split == "test"].copy()
    ds = batches(test, False)
    y = test.label
    scores = []
    for name in ["baseline", "optimized"]:
        model = keras.models.load_model(OUT / f"{name}.keras")
        prob = model.predict(ds, verbose=0).ravel()
        pred = prob >= .5
        tn, fp, fn, tp = metrics.confusion_matrix(y, pred, labels=[0,1]).ravel()
        scores.append(dict(model=name, accuracy=metrics.accuracy_score(y,pred),
                           precision=metrics.precision_score(y,pred,zero_division=0),
                           recall=tp/(tp+fn), specificity=tn/(tn+fp),
                           f1=metrics.f1_score(y,pred), auc=metrics.roc_auc_score(y,prob),
                           TN=tn, FP=fp, FN=fn, TP=tp))
        test[name] = prob
        report = metrics.classification_report(y,pred,target_names=CLASSES,zero_division=0)
        (OUT / f"{name}_classification.txt").write_text(report)
    test.to_csv(OUT / "predictions.csv", index=False)
    pd.DataFrame(scores).to_csv(OUT / "comparison.csv", index=False)


def gradcam(model, img):
    probe = keras.Model(model.input, [model.get_layer("features_3").output,
                                      model.get_layer("evidence").output])
    with tf.GradientTape() as tape:
        features, evidence = probe(img[None], training=False)
        score = tf.where(evidence >= 0, evidence, -evidence)
    weights = tf.reduce_mean(tape.gradient(score, features), axis=(1,2))
    heat = tf.nn.relu(tf.reduce_sum(features[0] * weights[0], axis=-1)).numpy()
    heat = cv2.resize(heat / max(heat.max(), 1e-9), (128,128))
    color = cv2.applyColorMap(np.uint8(255*heat), cv2.COLORMAP_INFERNO)[:,:,::-1]
    alpha = .65 * heat[:,:,None]
    return np.uint8(img*(1-alpha) + color*alpha)


if __name__ == "__main__":
    frame = pd.read_csv(OUT / "manifest.csv")
    fit_models(frame)
    evaluate(frame)

