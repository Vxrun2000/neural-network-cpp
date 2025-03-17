#ifndef SOFTMAX_HPP
#define SOFTMAX_HPP

#pragma once
#include "baselayer.hpp"
#include <Eigen/Dense>

class softmax : public baselayer
{
public:
    softmax(/* args */){}

    Eigen::MatrixXd forward(Eigen::MatrixXd out) override
    {
        out.colwise() -= out.rowwise().maxCoeff();
        out = out.array().exp();
        auto val = out.colwise().sum();
        for (size_t i = 0; auto rowref : out.rowwise())
        rowref /= val(i++);
        this->output = out;
        return out;
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd err) override
    {
        auto& out = this->output;
        //TODO
        return out.array() * (err).array(); 
    }

    ~softmax(){}

private:
    Eigen::MatrixXd output;
};

#endif
