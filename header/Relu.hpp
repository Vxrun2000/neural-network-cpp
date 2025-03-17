#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class Relu : baselayer
{
public:
    Relu();
    Eigen::MatrixXd forward(Eigen::MatrixXd &in)
    {
        this->input = in;
        return in.cwiseMax(0);
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd &error)
    {
        return (this->input <= 0).cast<double>().arrry() * error.array();
    }

    ~Relu();

private:
    Eigen::MatrixXd input;
};
