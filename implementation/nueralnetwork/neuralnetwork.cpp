#include <iostream>
#include <iomanip>
#include <FCneuralNet.hpp>
#include <FC_Layer.hpp>
#include <Relu.hpp>
#include <softmax.hpp>
#include <crossEntropy.hpp>
#include "mnist_loader.hpp"
#include "configreader.hpp"

size_t inverse_one_hot(const Eigen::MatrixXd &label)
{
    //return std::distance(label.begin(), std::max_element(label.begin(), label.end()));
    return 0;
}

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

    auto nnparams = configfile_to_nnparams(configfilepath);

    int numimages;
    int numlabels;
    int rows;
    int cols;

    auto trainimgs = read_mnist_images(nnparams.rel_path_train_images, numimages, rows, cols);
    auto trainlabels = read_mnist_labels(nnparams.rel_path_train_labels, numlabels);

    auto imagesize = rows * cols;
    auto outpotclasses = 10;

    crossEntropy ll;
    FCneuralNet network(ll);
    baselayer *FC1 = new FC_Layer(imagesize, nnparams.hidden_size, nnparams.learning_rate);
    baselayer *relu1 = new Relu();
    baselayer *FC2 = new FC_Layer(nnparams.hidden_size, outpotclasses, nnparams.learning_rate);
    baselayer *smax = new softmax();

    network.append(FC1);
    network.append(relu1);
    network.append(FC2);
    network.append(smax);

    for (size_t epochnum = 0; epochnum < nnparams.num_epochs; epochnum++)
    {
        for (size_t batchstart = 0; batchstart < numimages; batchstart += nnparams.batch_size)
        {
            auto imageset = trainimgs.middleRows(batchstart, nnparams.batch_size);
            auto labelset = trainlabels.middleRows(batchstart, nnparams.batch_size);
            auto loss = network.train(imageset, labelset);
            auto avgloss = loss.sum() / nnparams.batch_size;
            std::cout << "epoch is : " << std::setw(1) << epochnum
                      << " | th batch start is: " << std::setw(2) << (batchstart)
                      << " | avgloss : " << std::fixed << std::setw(6) << std::setfill('0') << std::setprecision(3) << avgloss << std::endl;
        }
    }

    auto testimgs = read_mnist_images(nnparams.rel_path_test_images, numimages, rows, cols);
    auto testlabels = read_mnist_labels(nnparams.rel_path_test_labels, numlabels);

    size_t correct{0}, total = numimages;
    size_t predicted{}, actual{};

    std::ofstream logfile(nnparams.rel_path_log_file);
    auto total_batches = total / nnparams.batch_size;

    for (size_t batchstart = 0; batchstart < numimages; batchstart+=nnparams.batch_size)
    {
        logfile << "Current batch: " << batchstart << std::endl;
        auto testimgsbatch = testimgs.middleRows(batchstart, nnparams.batch_size);
        auto testlabelsbatch = testimgs.middleRows(batchstart, nnparams.batch_size);
        auto outputs = network.forward(testimgsbatch);
        for (size_t i = 0; i < nnparams.batch_size; ++i)
        {
            predicted = inverse_one_hot(outputs.col(i));
            actual = inverse_one_hot(testlabelsbatch.col(i));
            logfile << " - image " << i + batchstart
                    << ": Prediction=" << predicted
                    << ". Label=" << actual << std::endl;
            if (predicted == actual)
                ++correct;
        }
    }
    if (true)
        std::cout << "accuracy on test data is " << 100 * static_cast<double>(correct) / total << "\n";
    return 0;
}

