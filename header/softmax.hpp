#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class softmax : baselayer
{
public:
    softmax(/* args */);

    Eigen::MatrixXd forward(Eigen::MatrixXd &in)
    {
        this->input = in;
        auto out = in;
        out.colwise() -= out.rowwise().maxCoeff();
        out = out.array().exp();
        auto val = out.colwise().sum();
        for (size_t i = 0; auto rowref : out.rowwise())
            rowref /= val(i++);
        return out;
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd &err)
    {
        error
    }

    ~softmax();

private:
    Eigen::MatrixXd input;
};
