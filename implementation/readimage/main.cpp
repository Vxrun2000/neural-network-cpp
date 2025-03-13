#include "header/mnist_loader.hpp"

int main(int argc, char const *argv[]) {
    if (argc != 4){
        argv[1] = "mnist-datasets/train-images.idx3-ubyte";
        argv[2] = "image_out.txt";
        argv[3] = "0";
      }
      std::string image_dataset_path(argv[1]);
      std::string image_tensor_out_path(argv[2]);
      size_t image_index=  std::stoull(argv[3]);
    std::string image_file = "./mnist-datasets/train-images.idx3-ubyte";
    std::string label_file = "./mnist-datasets/train-labels.idx1-ubyte";
    int num_images, rows, cols, num_labels;

    try {   
        Eigen::MatrixXd images = read_mnist_images(image_file, num_images, rows, cols);
        Eigen::MatrixXd labels = read_mnist_labels(label_file, num_labels);

        std::cout << "Loaded " << num_images << " images and " << num_labels << " labels.\n";
        std::cout << "First label (one-hot encoded): " << labels.row(0) << std::endl;
        
    } catch (const std::exception &e) {
        std::cerr << "Error: " << e.what() << std::endl;
        return EXIT_FAILURE;
    }

    return EXIT_SUCCESS;
}
