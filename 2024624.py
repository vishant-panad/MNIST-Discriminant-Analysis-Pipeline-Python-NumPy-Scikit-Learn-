import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.manifold import TSNE

# Loading and filtering data
print("Loading data...")
mnist_data_container = fetch_openml(
    'mnist_784', version=1, as_frame=False, parser='auto')
all_images = mnist_data_container.data
all_labels = mnist_data_container.target.astype(int)

# Filter only for digits 0, 1, and 2
only_digits_0_1_2_mask = np.isin(all_labels, [0, 1, 2])
filtered_images = all_images[only_digits_0_1_2_mask]
filtered_labels = all_labels[only_digits_0_1_2_mask]

# Normalize pixel values to be between 0 and 1
normalized_images = filtered_images / 255.0

# BALANCED SAMPLING (100 PER CLASS)


def get_exactly_100_samples_per_digit(images, labels):
    list_of_selected_images = []
    list_of_selected_labels = []

    for digit in [0, 1, 2]:

        all_indices_for_this_digit = np.where(labels == digit)[0]
        random_choice_indices = np.random.choice(
            all_indices_for_this_digit, 100, replace=False)
        list_of_selected_images.append(images[random_choice_indices])
        list_of_selected_labels.append(labels[random_choice_indices])

    return np.vstack(list_of_selected_images), np.hstack(list_of_selected_labels)


# Split pool to make sure train and test are distinct
pool_train_images, pool_test_images, pool_train_labels, pool_test_labels = train_test_split(
    normalized_images, filtered_labels, test_size=0.5, stratify=filtered_labels)

training_images, training_labels = get_exactly_100_samples_per_digit(
    pool_train_images, pool_train_labels)
testing_images, testing_labels = get_exactly_100_samples_per_digit(
    pool_test_images, pool_test_labels)

# MLE ESTIMATION (MEAN AND COVARIANCE)
dictionary_of_class_means = {}
dictionary_of_class_covariances = {}

for digit_class in [0, 1, 2]:
    # Extract only images belonging to the current digit
    images_in_this_class = training_images[training_labels == digit_class]
    num_samples = images_in_this_class.shape[0]
    num_features = images_in_this_class.shape[1]

    # Calculate Mean Vector
    mean_vector = np.mean(images_in_this_class, axis=0)
    dictionary_of_class_means[digit_class] = mean_vector

    # Calculating Covariance Matrix using lecture equation
    covariance_matrix = np.zeros((num_features, num_features))
    for i in range(num_samples):
        difference_from_mean = (
            images_in_this_class[i] - mean_vector).reshape(-1, 1)
        covariance_matrix += np.dot(difference_from_mean,
                                    difference_from_mean.T)

    mle_covariance = covariance_matrix / num_samples
    # Add small value (Regularization) to allow matrix inversion
    dictionary_of_class_covariances[digit_class] = mle_covariance + \
        np.eye(num_features) * 1e-6

# LDA AND QDA CLASSIFICATION LOGIC


def calculate_gaussian_log_score(image_vector, mean_vector, covariance_matrix):
    # this implements the Multivariate Gaussian formula
    dim = len(image_vector)
    diff = (image_vector - mean_vector).reshape(-1, 1)

    sign, log_determinant = np.linalg.slogdet(covariance_matrix)
    inverse_covariance = np.linalg.inv(covariance_matrix)

    exponent_part = -0.5 * np.dot(diff.T, np.dot(inverse_covariance, diff))
    constant_part = -0.5 * (dim * np.log(2 * np.pi) + log_determinant)

    return (constant_part + exponent_part).item()


# LDA (Shared Covariance)
shared_pooled_covariance = np.mean(
    list(dictionary_of_class_covariances.values()), axis=0)

qda_predictions = []
lda_predictions = []

for test_image in testing_images:
    qda_scores = [calculate_gaussian_log_score(
        test_image, dictionary_of_class_means[c], dictionary_of_class_covariances[c]) for c in [0, 1, 2]]
    lda_scores = [calculate_gaussian_log_score(
        test_image, dictionary_of_class_means[c], shared_pooled_covariance) for c in [0, 1, 2]]

    qda_predictions.append(np.argmax(qda_scores))
    lda_predictions.append(np.argmax(lda_scores))

# ACCURACY AND VISUALIZATION


def calculate_accuracy_percentage(true_labels, predicted_labels):
    # Using the indicator function logic [cite: 41, 43]
    correct_count = np.sum(true_labels == predicted_labels)
    return (correct_count / len(true_labels)) * 100


print(
    f"LDA Accuracy: {calculate_accuracy_percentage(testing_labels, np.array(lda_predictions)):.2f}%")
print(
    f"QDA Accuracy: {calculate_accuracy_percentage(testing_labels, np.array(qda_predictions)):.2f}%")

# t-SNE Plots


def generate_tsne_visualization(data, labels, title_text):
    tsne_engine = TSNE(n_components=2, random_state=42)
    two_dimensional_projection = tsne_engine.fit_transform(data)
    plt.figure(figsize=(8, 6))
    for d in [0, 1, 2]:
        plt.scatter(two_dimensional_projection[labels == d, 0],
                    two_dimensional_projection[labels == d, 1], label=f"Digit {d}")
    plt.title(title_text)
    plt.legend()
    plt.show()


generate_tsne_visualization(
    training_images, training_labels, "t-SNE: Training Set (100 samples per class)")
generate_tsne_visualization(
    testing_images, testing_labels, "t-SNE: Test Set (100 samples per class)")

# Discriminant value of a sample test point
first_test_point = testing_images[0]
print(
    f"\nDiscriminant Values for the first test sample (True Label: {testing_labels[0]}):")
for c in [0, 1, 2]:
    val = calculate_gaussian_log_score(
        first_test_point, dictionary_of_class_means[c], dictionary_of_class_covariances[c])
    print(f"Class {c} score: {val:.4f}")
