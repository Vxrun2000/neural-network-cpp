#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class crossEntropy : baselayer
{
public:
    crossEntropy();
    Eigen::MatrixXd forward(Eigen::MatrixXd &prediction, Eigen::MatrixXd &actual)
    {
        this->input = prediction; 
        return -(actual.array() * prediction.array().log()).rowwise().sum();
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd &actual)
    {
        return input - actual;
    }

    ~crossEntropy();

private:
    Eigen::MatrixXd input;
};
