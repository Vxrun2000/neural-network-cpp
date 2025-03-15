#include "header/mnist_loader.hpp"
#include <iostream>
#include <fstream>
#include <Eigen/Dense>
void visualize(Eigen::MatrixXd mat,int nrows,int ncolumns){
  mat.resize(nrows, ncolumns);
  auto mat2=mat.cast<bool>();
  std::cout<<mat2<<std::endl;
}

int main(int argc, char const *argv[]) {
    if (argc != 4){
        std::cerr << "Usage: " << argv[0] << " <image_dataset_input> <image_tensor_output> <image_index>\n";
        //return EXIT_FAILURE;
    }

    std::string image_dataset_input(argv[1]);//"../mnist-datasets/train-images.idx3-ubyte");
    std::string image_tensor_output(argv[2]);//""image_out.txt");
    size_t image_index = std::stoull(argv[3]);//""0");

    try {
        int num_images, rows, cols;

        Eigen::MatrixXd images = read_mnist_images(image_dataset_input, num_images, rows, cols);

        if (image_index >= num_images) {
            throw std::out_of_range("Image index out of range.");
        }

        Eigen::MatrixXd single_image = images.row(image_index);
        visualize(single_image,rows,cols);

        std::ofstream out(image_tensor_output);
        if (!out.is_open()) {
            throw std::runtime_error("Failed to open output file.");
        }

        out << 2 << std::endl;
        out << rows << std::endl;
        out << cols << std::endl;
        out << single_image.transpose() << std::endl;
        out.close();

        std::cout << "Successfully wrote image at index " << image_index << " to " << image_tensor_output << std::endl;

    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
