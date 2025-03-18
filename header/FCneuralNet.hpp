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

    Eigen::MatrixXd forward(Eigen::MatrixXd image)
    {

        for (auto &layer : net)
        {
            image = layer->forward(image);
        }

        return image;
    }

    void backward(Eigen::MatrixXd &label)
    {
        auto error = losslayer.backward(label);
        for (auto rbig = net.rbegin(); rbig != net.rend(); ++rbig)
        {
            auto layer = *rbig;
            error = layer->backward(error);
        }
    }

    Eigen::MatrixXd train(Eigen::MatrixXd images, Eigen::MatrixXd label)
    {
        auto res = this->forward(images);
        auto loss = losslayer.forward(res, label);
        this->backward(label);
        return loss;
    }

    ~FCneuralNet() {}

private:
    std::vector<baselayer *> net;
    crossEntropy losslayer;
};

#endif