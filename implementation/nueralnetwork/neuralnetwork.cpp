#include <FCneuralNet.hpp>

int main(int argc, char const *argv[])
{
    if (argc != 2)
    {
        std::cerr << "Usage: " << argv[0] << " <mnist config file>\n";
        // return EXIT_FAILURE;
    }

#if 1
    std::string configfilepath(argv[1]);
#else
    std::string configfilepath("../mnist-configs/input-ci.config");
#endif
    int inputsize = 784;
    int hiddensize = 500;
    int outputsize = 10;
    double learningrate = 1e-3;

    FCneuralNet network;
    base *FC1 = new FC_Layer(hiddensize, inputsize, learningrate);
    base *relu1 = new Relu();
    base *FC2 = new FC_Layer(outputsize, hiddensize, learningrate);
    base *smax = new softmax();
    base *loss = new crossEntropy();

    network.append(FC1);
    network.append(relu1);
    network.append(FC2);
    network.append(smax);

    network.forward();

    return EXIT_SUCCESS;
}
