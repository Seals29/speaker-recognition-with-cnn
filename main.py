import tensorflow as tf
import os
import numpy as np
from tensorflow import keras
import librosa
import soundfile as sf

DATASET_ROOT = "16000_pcm_speeches"
AUDIO_SUBFOLDER = "audio"
NOISE_SUBFOLDER = "noise"
DATASET_AUDIO_PATH = os.path.join(DATASET_ROOT, AUDIO_SUBFOLDER)
DATASET_NOISE_PATH = os.path.join(DATASET_ROOT, NOISE_SUBFOLDER)

VALID_SPLIT = 0.2
SHUFFLE_SEED = 43
SAMPLING_RATE = 16000
SCALE = 0.5
BATCH_SIZE = 128

#https://www.kaggle.com/kongaevans/speaker-recognition-dataaset/download

noise_paths = []
for noise in os.lisdir(DATASET_NOISE_PATH):
    subdir_path = os.path.join(DATASET_NOISE_PATH,noise)
    if os.path.isdir(subdir_path):
        noise_paths += [
            os.path.join(subdir_path, filepath)
            for filepath in os.listdir(subdir_path)
            if filepath.endswith(".wav")
        ]

def convert_noise_16000():
    for noise in noise_paths:
        audio_data, sampling_rate = librosa.load(noise, sr=None)
        if sampling_rate != SAMPLING_RATE:
            resampled = librosa.resample(y = audio_data, orig_sr=sampling_rate,target_sr=SAMPLING_RATE)
            sf.write(noise,audio_data,samplerate=SAMPLING_RATE)

convert_noise_16000()

def load_noise_sample(path):
    noise = tf.io.read_file(path)
    sample, sampling_rate = tf.audio.decode_wav(noise, desired_channels=1)
    slices = int(sample.shape[0] / SAMPLING_RATE)
    sample = tf.split(sample[: slices * SAMPLING_RATE], slices)
    return sample

noises = []
for path in noise_paths:
    sample = load_noise_sample(path)
    if sample:
        noises.extend(sample)
noises = tf.stack(noises)

audio_paths = []
labels = []
for label, name in enumerate(os.listdir(DATASET_AUDIO_PATH)):
    dir_path = os.path.join(DATASET_AUDIO_PATH, name)
    speaker_sample_paths = [
        os.path.join(dir_path, filepath)
        for filepath in os.listdir(dir_path)
        if filepath.endswith(".wav")
    ]
    audio_paths += speaker_sample_paths
    labels += [label] * len(speaker_sample_paths)

def path_to_audio(path):
    audio = tf.io.read_file(path)
    audio, _ = tf.audio.decode_wav(audio, desired_channels=1,desired_samples=SAMPLING_RATE)
    return audio

def paths_and_labels_to_dataset(audio_paths, labels):
    path_ds = tf.data.Dataset.from_tensor_slices(audio_paths)
    audio_ds = path_ds.map(lambda x: path_to_audio(x))
    label_ds = tf.data.Dataset.from_tensor_slices(labels)
    return tf.data.Dataset.zip((audio_ds, label_ds))

random = np.random.RandomState(SHUFFLE_SEED)
random.shuffle(audio_paths)
random = np.random.RandomState(SHUFFLE_SEED)
random.shuffle(labels)

count_sample = int(VALID_SPLIT * len(audio_paths))
train_audio_paths = audio_paths[:-count_sample]
train_labels = labels[:-count_sample]

valid_audio_paths = audio_paths[-count_sample:]
valid_labels = labels[-count_sample:]

train_ds = paths_and_labels_to_dataset(train_audio_paths, train_labels)
train_ds = train_ds.shuffle(buffer_size=BATCH_SIZE * 8, seed=SHUFFLE_SEED).batch(BATCH_SIZE)

valid_ds = paths_and_labels_to_dataset(valid_audio_paths, valid_labels)
valid_ds = valid_ds.shuffle(buffer_size=BATCH_SIZE * 8, seed=SHUFFLE_SEED).batch(BATCH_SIZE)

def get_spectogram(audio):
    audio = tf.squeeze(audio, axis=-1)
    fft = tf.signal.fft(
        tf.cast(tf.complex(real=audio, imag=tf.zeros_like(audio)), tf.complex64)
    )
    fft = tf.expand_dims(fft, axis=-1)
    return tf.math.abs(fft[:, :(audio.shape[1] // 2), :])

def add_noise(audio, noises, scale=SCALE):
    if noises is not None:
        tf_rnd = tf.random.uniform((tf.shape(audio)[0],), 0, noises.shape[0], dtype=tf.int32)
        noise = tf.gather(noises, tf_rnd, axis=0)
        prop = tf.math.reduce_max(audio, axis=1) / tf.math.reduce_max(noise, axis=1)
        prop = tf.repeat(tf.expand_dims(prop, axis=1), tf.shape(audio)[1], axis=1)
        audio = audio + noise * prop * scale
    return audio

train_ds = train_ds.map(lambda x, y: (add_noise(x, noises), y),
                        num_parallel_calls=tf.data.AUTOTUNE)

train_ds = train_ds.map(lambda x, y: (get_spectogram(x), y),
                        num_parallel_calls=tf.data.AUTOTUNE)

train_ds = train_ds.prefetch(tf.data.AUTOTUNE)

valid_ds = valid_ds.map(lambda x, y: (get_spectogram(x), y),
                        num_parallel_calls=tf.data.AUTOTUNE)
valid_ds = valid_ds.prefetch(tf.data.AUTOTUNE)

def residual_block(x, filters, conv_num = 3):
    shortcut = keras.layers.Conv1D(filters, 1, padding="same")(x)
    for i in range(conv_num - 1):
        x = keras.layers.Conv1D(filters, 3, padding="same")(x)
        x = keras.layers.Activation("relu")(x)
    x = keras.layers.Conv1D(filters, 3, padding="same")(x)
    x = keras.layers.Add()([x, shortcut])
    x = keras.layers.Activation("relu")(x)
    return keras.layers.MaxPool1D(pool_size=2, strides=2)(x)

def build_model(input_shape, num_classes):
    inputs = keras.layers.Input(shape=input_shape, name="input")
    x = residual_block(inputs, 16, 2)
    x = residual_block(x, 32 ,2)
    x = residual_block(x, 64 ,3)
    x = residual_block(x, 128 ,3)
    x = residual_block(x, 128 ,3)
    x = keras.layers.AveragePooling1D(pool_size=3, strides=3)(x)
    x = keras.layers.Flatten()(x)
    x = keras.layers.Dense(256, activation="relu")(x)
    x = keras.layers.Dense(128, activation="relu")(x)
    outputs = keras.layers.Dense(num_classes, activation="softmax" name="output")(x)
    return keras.models.Model(inputs=inputs, outputs=outputs)

model = build_model((SAMPLING_RATE // 2, 1), len(os.listdir(DATASET_AUDIO_PATH)))
model.summary()

model.compile(optimizer="Adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])

earlystopping = keras.callbacks.EarlyStopping(patience=10, restore_best_weights=True)
modelcheckpoint = keras.callbacks.ModelCheckpoints("model.h5", monitor="val_accuracy", save_best_only=True)

model.fit(train_ds, epochs=10, validation_data = valid_ds, callbacks=[earlystopping, modelcheckpoint])
print(model.evaluate(valid_ds))

SAMPLES = 10
test_ds = paths_and_labels_to_dataset(valid_audio_paths, valid_labels)
test_ds = test_ds.shuffle(buffer_size=BATCH_SIZE * 8, seed=SHUFFLE_SEED).batch(BATCH_SIZE)
test_ds = test_ds.map(lambda x, y: (add_noise(x, noises), y))

for audio, label in test_ds.take(1):
    fft = get_spectogram(audio)
    y_pred = model.predict(fft)
    rnd = np.random.randint(0, BATCH_SIZE, SAMPLES)
    audios = audio.numpy()[rnd,:,:]
    labels = label.numpy()[rnd]

    y_predict = np.argmax(y_pred, axis=-1)
    class_names = os.listdir(DATASET_AUDIO_PATH)
    for index in range(SAMPLES):
        speaker = class_names[labels[index]]
        predicted_speaker = class_names[y_predict[index]]
        print(f"Speaker: {speaker}")
        print(f"Predicted Speaker: {predicted_speaker}")


