#ifndef FC_LAYER_HPP
#define FC_LAYER_HPP

#pragma once

#include "baselayer.hpp"
#include <Eigen/Dense>

struct FC_Layer : public baselayer
{

public:
    FC_Layer(int isize, int osize, double lrate) : inputsize(isize), outputsize(osize), learningrate(lrate)
    {
        // image b x 784
        weights_bias = Eigen::MatrixXd::Random(inputsize + 1, outputsize); // 785 x 100
    }

    Eigen::MatrixXd forward(Eigen::MatrixXd in) override
    {
        append_and_save(input);
        return this->input * weights_bias; //  b * 784 * 785 x 100
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd error) override
    {
        auto gradval = (this->input).transpose() * error;
        weights_bias -= learningrate * gradval;
        return error * this->weights_bias.block(1, 1, inputsize, outputsize);
    }

    ~FC_Layer(){}

private:
    void append_and_save(const Eigen::MatrixXd &in) 
    {
        this->input = Eigen::MatrixXd::Zero(in.rows(), in.cols() + 1);
        this->input << in, Eigen::RowVectorXd::Ones(in.rows()).transpose();
    }
    Eigen::MatrixXd weights_bias;
    Eigen::MatrixXd input;
    int inputsize, outputsize;
    double learningrate;
};

#endif