#ifndef FCNEURALNET
#define FCNEURALNET

#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <cfloat>

#include "configreader.hpp"

class FCNeuralnet
{

public: // functions
    FCNeuralnet(const size_t &inputsize, const size_t &no_of_outputs, const NeuralNetworkParams &nnparm) : inputsize(inputsize),
                                                                                                           outputsize(no_of_outputs),
                                                                                                           nnparams(nnparm),
                                                                                                           output()
    {
        weight_bias[0] = Eigen::MatrixXd::Random(nnparams.hidden_size, inputsize + 1);
        weight_bias[1] = Eigen::MatrixXd::Random(outputsize, nnparams.hidden_size + 1);
    }

    Eigen::MatrixXd train(const Eigen::MatrixXd &img, const Eigen::MatrixXd &labels)
    {
        forward(img);
        backward(img, labels);
        return crossentropyloss(labels);
    }

    Eigen::MatrixXd forward(const Eigen::MatrixXd &images)
    {
        auto padded_image = pad_data(images);
        hiddernlayers = weight_bias[0] * padded_image;
        activationlayers = Relu(hiddernlayers);
        padded_image = pad_data(activationlayers);
        Eigen::MatrixXd hiddedlayer2 = weight_bias[1] * padded_image;
        output = softmax(hiddedlayer2);
        return output;
    }

private:
    inline Eigen::MatrixXd crossentropyloss(const Eigen::MatrixXd &actual_out) const
    {
        return -(actual_out.array() * output.array().log()).colwise().sum();
    }

    inline void backward(const Eigen::MatrixXd &images, const Eigen::MatrixXd &actual_out)
    {
        Eigen::MatrixXd dz1 = output - actual_out;
        Eigen::MatrixXd dw = dz1 * activationlayers.transpose() / nnparams.batch_size;
        Eigen::MatrixXd db = dz1.rowwise().sum() / nnparams.batch_size;
        Eigen::MatrixXd gradval1(weight_bias[1].rows(), weight_bias[1].cols());
        gradval1 << dw, db;
        Eigen::MatrixXd internalterm = weight_bias[1].leftCols(weight_bias[1].cols() - 1).transpose() * dz1;
        Eigen::MatrixXd dz0 = (internalterm).array() * dev_Relu(hiddernlayers).array();
        dw = dz0 * images.transpose();
        db = dz0.rowwise().sum() / nnparams.batch_size;

        Eigen::MatrixXd gradval0(weight_bias[0].rows(), weight_bias[0].cols());
        gradval0 << dw, db;

        weight_update(gradval0, gradval1);
    }

    inline Eigen::MatrixXd dev_Relu(const Eigen::MatrixXd &mat)
    {
        return (mat.array() >= 0).cast<double>();
    }

    inline Eigen::MatrixXd Relu(const Eigen::MatrixXd &hlayer)
    {
        return hlayer.cwiseMax(0);
    }

    inline Eigen::MatrixXd softmax(Eigen::MatrixXd alayer)
    {
        alayer.rowwise() -= alayer.colwise().maxCoeff();
        alayer = alayer.array().exp();
        Eigen::VectorXd val = alayer.colwise().sum();
        size_t i = 0;
        for (auto coloumref : alayer.colwise())
            coloumref /= val(i++);
        return alayer;
    }

    inline void weight_update(const Eigen::MatrixXd &gradval0, const Eigen::MatrixXd &gradval1)
    {
        weight_bias[0] -= nnparams.learning_rate * gradval0;
        weight_bias[1] -= nnparams.learning_rate * gradval1;
    }

    Eigen::MatrixXd pad_data(const Eigen::MatrixXd &blk)
    {
        Eigen::MatrixXd newmat(blk.rows() + 1, blk.cols());
        newmat << blk, Eigen::RowVectorXd::Ones(blk.cols());
        return newmat;
    }

private:
    const size_t inputsize;
    const size_t outputsize;
    const NeuralNetworkParams nnparams;
    std::array<Eigen::MatrixXd, 2> weight_bias;
    Eigen::MatrixXd hiddernlayers;
    Eigen::MatrixXd activationlayers;
    Eigen::MatrixXd output;
};

#if 0
size_t inverse_one_hot(const Eigen::RowVectorXd &label)
{
    size_t res = 0;
    for (const auto &val : label)
    {
        if (val == 0)
        {
            ++res;
            continue;
        }
        else
            break;
    }

    return res;
}
#else
size_t inverse_one_hot(const Eigen::RowVectorXd  &label)
{
    return std::distance(label.begin(), std::max_element(label.begin(), label.end()));
}
#endif

#endif