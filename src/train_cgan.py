import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import numpy as np
import matplotlib.pyplot as plt
import os

tf.get_logger().setLevel('ERROR')

BUFFER_SIZE = 60000
BATCH_SIZE = 64
IMG_SHAPE = (28, 28, 1)
NOISE_DIM = 128
NUM_CLASSES = 10 

def load_and_preprocess_data():
    (train_images, train_labels), (_, _) = keras.datasets.mnist.load_data()
    train_images = np.expand_dims(train_images, axis=-1)
    train_images = (train_images.astype('float32') - 127.5) / 127.5
    train_labels = keras.utils.to_categorical(train_labels, NUM_CLASSES)
    dataset = tf.data.Dataset.from_tensor_slices((train_images, train_labels))
    dataset = dataset.shuffle(BUFFER_SIZE).batch(BATCH_SIZE)
    dataset = dataset.prefetch(tf.data.AUTOTUNE)
    return dataset


def build_generator():
    noise_input = layers.Input(shape=(NOISE_DIM,), name='noise_input')
    label_input = layers.Input(shape=(NUM_CLASSES,), name='label_input')
    combined = layers.Concatenate()([noise_input, label_input])
    x = layers.Dense(7 * 7 * 512, use_bias=False)(combined)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Reshape((7, 7, 512))(x)
    x = layers.Conv2DTranspose(256, (5, 5), strides=(2, 2), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(128, (5, 5), strides=(2, 2), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(64, (3, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    x = layers.Conv2DTranspose(32, (3, 3), strides=(1, 1), padding='same', use_bias=False)(x)
    x = layers.BatchNormalization()(x)
    x = layers.ReLU()(x)
    output = layers.Conv2DTranspose(1, (3, 3), strides=(1, 1), padding='same',
                                    use_bias=False, activation='tanh', name='generator_output')(x)

    model = keras.Model(inputs=[noise_input, label_input], outputs=output, name='generator')
    return model

def build_discriminator():
    img_input = layers.Input(shape=IMG_SHAPE, name='img_input')
    label_input = layers.Input(shape=(NUM_CLASSES,), name='label_input')
    label_projection = layers.Dense(28 * 28, use_bias=False)(label_input)
    label_projection = layers.Reshape((28, 28, 1))(label_projection)
    combined = layers.Concatenate()([img_input, label_projection])
    x = layers.Conv2D(64, (5, 5), strides=(2, 2), padding='same')(combined)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv2D(128, (5, 5), strides=(2, 2), padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv2D(256, (3, 3), strides=(1, 1), padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Conv2D(512, (3, 3), strides=(1, 1), padding='same')(x)
    x = layers.LeakyReLU(alpha=0.2)(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Flatten()(x)
    output = layers.Dense(1, name='discriminator_output')(x)
    model = keras.Model(inputs=[img_input, label_input], outputs=output, name='discriminator')
    return model


cross_entropy = keras.losses.BinaryCrossentropy(from_logits=True)

def discriminator_loss(real_output, fake_output):
    real_loss = cross_entropy(tf.ones_like(real_output), real_output)
    fake_loss = cross_entropy(tf.zeros_like(fake_output), fake_output)
    return real_loss + fake_loss

def generator_loss(fake_output):
    return cross_entropy(tf.ones_like(fake_output), fake_output)

generator_optimizer = keras.optimizers.Adam(learning_rate=0.0003, beta_1=0.5)
discriminator_optimizer = keras.optimizers.Adam(learning_rate=0.0001, beta_1=0.5)

def generate_and_save_images(generator, epoch, save_dir='generated_images'):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    fig = plt.figure(figsize=(20, 8))

    for digit in range(10):
        label = np.zeros((1, NUM_CLASSES))
        label[0, digit] = 1.0
        label = tf.convert_to_tensor(label, dtype=tf.float32)
        for sample in range(4):
            noise = tf.random.normal([1, NOISE_DIM])
            generated = generator([noise, label], training=False)
            plt.subplot(10, 4, digit * 4 + sample + 1)
            img = (generated[0] + 1) / 2.0
            plt.imshow(np.clip(img[:, :, 0], 0, 1), cmap='gray', interpolation='bilinear')
            plt.axis('off')
            if sample == 0:
                plt.ylabel(f'Цифра {digit}', fontsize=12, rotation=0, labelpad=30)

    plt.suptitle(f'Генерация цифр по классам - Эпоха {epoch}', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f'digits_by_class_epoch_{epoch:04d}.png'),
                dpi=150, bbox_inches='tight', facecolor='white')
    plt.close(fig)


@tf.function
def train_step(images, labels, generator, discriminator):
    batch_size = tf.shape(images)[0]
    noise = tf.random.normal([batch_size, NOISE_DIM])
    fake_labels = tf.random.uniform([batch_size], maxval=NUM_CLASSES, dtype=tf.int32)
    fake_labels = tf.one_hot(fake_labels, NUM_CLASSES)

    with tf.GradientTape() as gen_tape, tf.GradientTape() as disc_tape:
        generated_images = generator([noise, fake_labels], training=True)
        real_output = discriminator([images, labels], training=True)
        fake_output = discriminator([generated_images, fake_labels], training=True)

        gen_loss = generator_loss(fake_output)
        disc_loss = discriminator_loss(real_output, fake_output)

    gradients_of_generator = gen_tape.gradient(gen_loss, generator.trainable_variables)
    gradients_of_discriminator = disc_tape.gradient(disc_loss, discriminator.trainable_variables)

    gradients_of_generator = [tf.clip_by_norm(g, 1.0) for g in gradients_of_generator]
    gradients_of_discriminator = [tf.clip_by_norm(g, 1.0) for g in gradients_of_discriminator]

    generator_optimizer.apply_gradients(zip(gradients_of_generator, generator.trainable_variables))
    discriminator_optimizer.apply_gradients(zip(gradients_of_discriminator, discriminator.trainable_variables))

    return gen_loss, disc_loss

def train(dataset, epochs, generator, discriminator):
    print("Начало обучение условной GAN ")
    for epoch in range(epochs):
        epoch_gen_loss = 0
        epoch_disc_loss = 0
        num_batches = 0
        for image_batch, label_batch in dataset:
            gen_loss, disc_loss = train_step(image_batch, label_batch, generator, discriminator)
            epoch_gen_loss += gen_loss
            epoch_disc_loss += disc_loss
            num_batches += 1

        avg_gen_loss = epoch_gen_loss / num_batches
        avg_disc_loss = epoch_disc_loss / num_batches

        print(f"Эпоха {epoch + 1:03d}/{epochs:03d} | "
              f"Gen: {avg_gen_loss:.4f} | Disc: {avg_disc_loss:.4f}")

        if (epoch + 1) % 5 == 0:
            generate_and_save_images(generator, epoch + 1)


if __name__ == "__main__":
    print("Условная GAN для генерации цифр")
    train_dataset = load_and_preprocess_data()
    print("Данные MNIST с метками загружены")
    generator = build_generator()
    discriminator = build_discriminator()
    EPOCHS = 50
    train(train_dataset, EPOCHS, generator, discriminator)
    os.makedirs('saved_models', exist_ok=True)
    generator.save('saved_models/cgan_generator.h5')
    print("\n Модель сохранена в saved_models/cgan_generator.h5")
    print("\n Генерация финальных изображений ...")
    fig = plt.figure(figsize=(20, 10))

    for digit in range(10):
        label = np.zeros((1, NUM_CLASSES))
        label[0, digit] = 1.0
        label = tf.convert_to_tensor(label, dtype=tf.float32)
        for sample in range(5):
            noise = tf.random.normal([1, NOISE_DIM])
            generated = generator([noise, label], training=False)

            plt.subplot(10, 5, digit * 5 + sample + 1)
            img = (generated[0] + 1) / 2.0
            plt.imshow(np.clip(img[:, :, 0], 0, 1), cmap='gray', interpolation='bilinear')
            plt.axis('off')
            if sample == 0:
                plt.ylabel(f'{digit}', fontsize=14, rotation=0, labelpad=20)

    plt.suptitle('ГЕНЕРАЦИЯ ЦИФР ПО ЗАДАННЫМ КЛАССАМ', fontsize=18, fontweight='bold')
    plt.tight_layout()

    os.makedirs('final_results', exist_ok=True)
    plt.savefig('final_results/cgan_final_result.png', dpi=300, bbox_inches='tight')
    plt.close(fig)
    fig, axes = plt.subplots(2, 5, figsize=(15, 6))
    axes = axes.flatten()

    for digit in range(10):
        label = np.zeros((1, NUM_CLASSES))
        label[0, digit] = 1.0
        label = tf.convert_to_tensor(label, dtype=tf.float32)
        noise = tf.random.normal([1, NOISE_DIM])
        generated = generator([noise, label], training=False)
        img = (generated[0] + 1) / 2.0
        axes[digit].imshow(np.clip(img[:, :, 0], 0, 1), cmap='gray', interpolation='bilinear')
        axes[digit].set_title(f'Цифра {digit}', fontsize=14, fontweight='bold')
        axes[digit].axis('off')

    plt.suptitle('ДЕТАЛИЗИРОВАННЫЕ ИЗОБРАЖЕНИЯ ЦИФР', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig('final_results/detailed_digits_correct.png', dpi=300, bbox_inches='tight')
    plt.close(fig)

