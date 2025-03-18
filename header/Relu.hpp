#ifndef RELU_HPP
#define RELU_HPP

#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class Relu : public baselayer
{
public:
    Relu(){}
    Eigen::MatrixXd forward(Eigen::MatrixXd in) override
    {
        this->input_tensor = in;
        return in.cwiseMax(0);
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd error) override
    {
        return ((this->input_tensor).array() > 0.0).select(error, 0) ;
    }

    ~Relu(){}

private:
    Eigen::MatrixXd input_tensor;
};

#endif