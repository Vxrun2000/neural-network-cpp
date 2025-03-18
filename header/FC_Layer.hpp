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
        weights_bias = Eigen::MatrixXd::Random(inputsize + 1, outputsize); // 785 * 500 
    }

    Eigen::MatrixXd forward(Eigen::MatrixXd in) override
    {
        input_tensor_ = append_and_return(in);
        return input_tensor_ * weights_bias; //  b x 785 * 785 x 500 
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd error_tensor) override
    {
        Eigen::MatrixXd gradval = input_tensor_.transpose() * error_tensor;
        weights_bias -= learningrate * gradval;
        return error_tensor * weights_bias.topRows(inputsize).transpose();
    }

    ~FC_Layer() {}

private:
    Eigen::MatrixXd append_and_return(Eigen::MatrixXd &in)
    {
        Eigen::MatrixXd newmat = Eigen::MatrixXd::Ones(in.rows(), in.cols() + 1);
        newmat.leftCols(in.cols()) = in;
        return newmat;
    }
    Eigen::MatrixXd weights_bias;
    Eigen::MatrixXd input_tensor_;
    int inputsize, outputsize;
    double learningrate;
};

#endif