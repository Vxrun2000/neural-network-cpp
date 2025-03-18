#ifndef SOFTMAX_HPP
#define SOFTMAX_HPP

#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class softmax : public baselayer
{
public:
    softmax(/* args */) {}

    Eigen::MatrixXd forward(Eigen::MatrixXd input_tensor) override
    {
        // b x 10
        Eigen::MatrixXd shifted_input = input_tensor.array().rowwise() - input_tensor.rowwise().maxCoeff().array();
        result_tensor_ = shifted_input.array().exp();
        result_tensor_ = result_tensor_.array().colwise() / result_tensor_.rowwise().sum().array();
        return result_tensor_;
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd err) override
    {
        return err;
    }

    ~softmax() {}

private:
    Eigen::MatrixXd result_tensor_;
};

#endif
