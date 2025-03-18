#ifndef CROSSENTROPY_HPP
#define CROSSENTROPY_HPP

#pragma once
#include <Eigen/Dense>

class crossEntropy
{
public:
    crossEntropy() {}

    Eigen::MatrixXd forward(Eigen::MatrixXd prediction_tensor, Eigen::MatrixXd label_tensor)
    {
        prediction_tensor_ = prediction_tensor.array() + std::numeric_limits<double>::epsilon();
        return (label_tensor.array() * -prediction_tensor_.array().log());
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd label_tensor)
    {
        return prediction_tensor_ - label_tensor;
    }

    ~crossEntropy() {}

private:
    Eigen::MatrixXd prediction_tensor_;
};

#endif