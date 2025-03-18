#include <iostream>
#include <iomanip>
#include <FCneuralNet.hpp>
#include <FC_Layer.hpp>
#include <Relu.hpp>
#include <softmax.hpp>
#include <crossEntropy.hpp>
#include "mnist_loader.hpp"
#include "configreader.hpp"

int main(int argc, char const *argv[])
{
    std::string configfilepath;
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <mnist config file>\n";
        configfilepath = "../mnist-configs/input-ci.config";
    }
    else
        configfilepath = argv[1];

    auto nn = configfile_to_nnparams(configfilepath);

    int numimages;
    int numlabels;
    int rows;
    int cols;

    auto trainimgs = read_mnist_images(nn.rel_path_train_images, numimages, rows, cols);
    auto trainlabels = read_mnist_labels(nn.rel_path_train_labels, numlabels);

    auto imagesize = rows * cols;
    auto outpotclasses = 10;

    crossEntropy ll;
    FCneuralNet network(ll);
    baselayer *FC1 = new FC_Layer(imagesize, nn.hidden_size, nn.learning_rate);
    baselayer *relu1 = new Relu();
    baselayer *FC2 = new FC_Layer(nn.hidden_size, outpotclasses, nn.learning_rate);
    baselayer *smax = new softmax();

    network.append(FC1);
    network.append(relu1);
    network.append(FC2);
    network.append(smax);

    auto numbatches = numimages / nn.batch_size;
    for (size_t epochnum = 0; epochnum < nn.num_epochs; epochnum++)
    {
        for (size_t batchstart = 0; batchstart < numbatches; batchstart += nn.batch_size)
        {
            Eigen::MatrixXd imageset = trainimgs.middleRows(batchstart, nn.batch_size).transpose();
            Eigen::MatrixXd labelset = trainlabels.middleRows(batchstart, nn.batch_size).transpose();
            auto loss = network.train(imageset, labelset);
            auto avgloss = loss.sum() / nn.batch_size;
            std::cout << "epoch is : " << std::setw(1) << epochnum
                      << " | th batch start is: " << std::setw(2) << (batchstart)
                      << " | avgloss : " << std::fixed << std::setw(6) << std::setfill('0') << std::setprecision(3) << avgloss << std::endl;
        }
    }

    return EXIT_SUCCESS;
}
