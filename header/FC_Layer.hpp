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
        weights_bias = Eigen::MatrixXd::Random(outputsize, inputsize + 1); // 500 x 785
    }

    Eigen::MatrixXd forward(Eigen::MatrixXd in) override
    {
        append_and_save(in);
        return weights_bias * in; //  b * 784 * 785 x 100
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd error) override
    {
        Eigen::MatrixXd dw = error * (this->input).transpose();
        auto batchsize = this->input.cols();
        Eigen::MatrixXd db = error.rowwise().sum() / batchsize;
        Eigen::MatrixXd gradval(weights_bias.rows(), weights_bias.cols());
        gradval << dw, db;
        weights_bias -= learningrate * gradval;
        auto blk = this->weights_bias.leftCols(dw.cols());
        return blk.transpose() * error;
    }

    ~FC_Layer() {}

private:
    void append_and_save(Eigen::MatrixXd &in)
    {
        this->input = in;
        Eigen::MatrixXd newmat = Eigen::MatrixXd::Ones(in.rows() + 1, in.cols());
        newmat.topRows(in.rows()) = in;
        in = newmat;
    }
    Eigen::MatrixXd weights_bias;
    Eigen::MatrixXd input;
    int inputsize, outputsize;
    double learningrate;
};

#endif