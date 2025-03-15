#pragma once
#include <iostream>
#include <fstream>
#include <vector>
#include <cstdint>
#include <Eigen/Dense>

// Function to swap endianness
uint32_t swap_endian(uint32_t val) {
    return ((val >> 24) & 0x000000FF) |
           ((val >> 8)  & 0x0000FF00) |
           ((val << 8)  & 0x00FF0000) |
           ((val << 24) & 0xFF000000);
}

// Function to read MNIST images
Eigen::MatrixXd read_mnist_images(const std::string &filename, int &num_images, int &rows, int &cols) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open file: " + filename);

    uint32_t magic_number, num_items, num_rows, num_cols;
    file.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
    file.read(reinterpret_cast<char*>(&num_items), sizeof(num_items));
    file.read(reinterpret_cast<char*>(&num_rows), sizeof(num_rows));
    file.read(reinterpret_cast<char*>(&num_cols), sizeof(num_cols));

    // Convert from big-endian
    num_images = swap_endian(num_items);
    rows = swap_endian(num_rows);
    cols = swap_endian(num_cols);

    Eigen::MatrixXd images(num_images, rows * cols);
for (int i = 0; i < num_images; i++) {
    std::vector<uint8_t> buffer(rows * cols);
    file.read(reinterpret_cast<char*>(buffer.data()), rows * cols);

    // Convert uint8_t to double
    std::vector<double> double_buffer(rows * cols);
    for (int j = 0; j < rows * cols; j++) {
        double_buffer[j] = buffer[j] / 255.0; // Normalize pixel values
    }

    // Map to Eigen matrix
    Eigen::MatrixXd img_matrix = Eigen::Map<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>(double_buffer.data(), rows, cols);

    // Store row-wise in images
    images.row(i) = Eigen::Map<Eigen::RowVectorXd>(img_matrix.data(), rows * cols);
}

    file.close();
    return images;
}

// Function to read MNIST labels
Eigen::MatrixXd read_mnist_labels(const std::string &filename, int &num_labels) {
    std::ifstream file(filename, std::ios::binary);
    if (!file.is_open()) throw std::runtime_error("Cannot open file: " + filename);

    uint32_t magic_number, num_items;
    file.read(reinterpret_cast<char*>(&magic_number), sizeof(magic_number));
    file.read(reinterpret_cast<char*>(&num_items), sizeof(num_items));

    num_labels = swap_endian(num_items);
    Eigen::MatrixXd labels = Eigen::MatrixXd::Zero(num_labels, 10);

    for (int i = 0; i < num_labels; i++) {
        uint8_t label;
        file.read(reinterpret_cast<char*>(&label), 1);
        labels(i, label) = 1.0;  // One-hot encoding
    }
    file.close();
    return labels;
}
