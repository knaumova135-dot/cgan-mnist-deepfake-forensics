import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
import os

NOISE_DIM = 128
NUM_CLASSES = 10

def load_model(model_path='saved_models/cgan_generator.h5'):
    if not os.path.exists(model_path):
        print(f"Ошибка: файл {model_path} не найден!")
        return None
    model = tf.keras.models.load_model(model_path)
    print("Модель успешно загружена!")
    return model

def generate_digit(generator, digit, num_samples=5):
    label = np.zeros((num_samples, NUM_CLASSES))
    label[:, digit] = 1.0
    label = tf.convert_to_tensor(label, dtype=tf.float32)
    noise = tf.random.normal([num_samples, NOISE_DIM])
    generated = generator([noise, label], training=False)
    generated = (generated + 1) / 2.0 

    return generated.numpy()

def show_and_save_digits(images, digit):
    os.makedirs('generated', exist_ok=True)
    plt.figure(figsize=(12, 3))
    for i in range(len(images)):
        plt.subplot(1, len(images), i + 1)
        plt.imshow(images[i, :, :, 0], cmap='gray')
        plt.axis('off')
        plt.title(f'{digit}')

    filename = f'generated/digit_{digit}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    plt.close()
    print(f" Изображение сохранено: {filename}")
    for i in range(len(images)):
        plt.figure(figsize=(3, 3))
        plt.imshow(images[i, :, :, 0], cmap='gray')
        plt.axis('off')
        plt.savefig(f'generated/digit_{digit}_{i + 1}.png', dpi=150, bbox_inches='tight')
        plt.close()


def main():
    print("Генерация рукописных цифр")
    generator = load_model()
    if generator is None:
        return

    while True:
        digit = input("Введите цифру от 0 до 9 (или 'exit' для выхода): ")

        if digit.lower() == 'exit':
            break

        if not digit.isdigit() or int(digit) not in range(10):
            print("Ошибка: введите число от 0 до 9")
            continue

        digit = int(digit)
        num = input("Сколько изображений сгенерировать? (по умолчанию 5): ")

        try:
            num_samples = int(num) if num else 5
            num_samples = max(1, min(10, num_samples))
        except:
            num_samples = 5

        print(f"Генерирую {num_samples} изображений цифры {digit}...")
        images = generate_digit(generator, digit, num_samples)
        show_and_save_digits(images, digit)


if __name__ == "__main__":
    main()
