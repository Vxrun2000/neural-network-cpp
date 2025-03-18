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
        this->input = in;
        return in.cwiseMax(0);
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd error) override
    {
        return error.array() * ((this->input).array() >= 0.0).cast<double>() ;
    }

    ~Relu(){}

private:
    Eigen::MatrixXd input;
};

#endif