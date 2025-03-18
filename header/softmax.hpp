#ifndef SOFTMAX_HPP
#define SOFTMAX_HPP

#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class softmax : public baselayer
{
public:
    softmax(/* args */) {}

    Eigen::MatrixXd forward(Eigen::MatrixXd in) override
    {
        this->output = (in.rowwise() - in.colwise().maxCoeff()).array().exp();
        auto val = (this->output).colwise().sum();
        for (auto col : (this->output).rowwise())
        {
            col = col.array() / val.array();
        }
        return this->output;
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd err) override
    {
        return err;
    }

    ~softmax() {}

private:
    Eigen::MatrixXd output;
};

#endif
