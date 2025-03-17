#ifndef FCNEURALNET
#define FCNEURALNET

#pragma once

#include "baselayer.hpp"
#include "crossEntropy.hpp"

#include <Eigen/Dense>
#include <vector>
#include <ranges>

class FCneuralNet
{
    /* data */
public:
    FCneuralNet(crossEntropy lossl) : losslayer(lossl) {};
    void append(baselayer *layer)
    {
        net.push_back(layer);
    }

    Eigen::MatrixXd forward(Eigen::MatrixXd &image)
    {

        for (auto &layer : net)
        {
            image = layer->forward(image);
        }
        return image;
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd &image)
    {

        for (auto &layer : std::ranges::reverse_view(net))
        {
            image = layer->forward(image);
        }
        return image;
    }

    ~FCneuralNet(){}

private:
    std::vector<baselayer *> net;
    crossEntropy losslayer;
};

#endif