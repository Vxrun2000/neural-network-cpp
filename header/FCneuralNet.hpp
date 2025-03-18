#ifndef FCNEURALNET
#define FCNEURALNET

#pragma once

#include <Eigen/Dense>
#include <cmath>
#include <algorithm>
#include <iostream>
#include <cfloat>

#include "configreader.hpp"

constexpr size_t lay = 2;

class FCNeuralnet
{

public: // functions
    FCNeuralnet(const size_t &inputsize, const size_t &no_of_outputs, const NeuralNetworkParams &nnparm) : inputlayersize(inputsize),
                                                                                                         output_classes(no_of_outputs),
                                                                                                         nnparams(nnparm),
                                                                                                         intrainmode(true),
                                                                                                         output()
    {
        weight_bias[0] = Eigen::MatrixXd::Random(nnparams.hidden_size, inputlayersize + 1);
        weight_bias[1] = Eigen::MatrixXd::Random(output_classes, nnparams.hidden_size + 1);
    }

    Eigen::MatrixXd train(const Eigen::MatrixXd &img, const Eigen::MatrixXd &labels)
    {
        forward(img);
        backwardPass(img, labels);
        return crossentropyloss(labels);
    }

    inline Eigen::MatrixXd crossentropyloss(const Eigen::MatrixXd &actual_out) const
    {
        return -(actual_out.array() * output.array().log()).colwise().sum();
    }

    inline Eigen::MatrixXd forward(const Eigen::MatrixXd &images)
    {
        hiddernlayers = weight_bias[0] * appended(images);             
        activationlayers = ReLU(hiddernlayers);                        
        output = softmax(weight_bias[1] * appended(activationlayers)); 
        return output;
    }

private: // functions
    inline void backwardPass(const Eigen::MatrixXd &images, const Eigen::MatrixXd &actual_out)
    {
        Eigen::MatrixXd dz1 = output - actual_out;                                     // 10 x B
        Eigen::MatrixXd dw = dz1 * activationlayers.transpose() / nnparams.batch_size; // 10x500
        Eigen::MatrixXd db = dz1.rowwise().sum() / nnparams.batch_size;                // 10 x 1
        Eigen::MatrixXd dwb1(weight_bias[1].rows(), weight_bias[1].cols());            // 10 x 501
        dwb1 << dw, db;
        Eigen::MatrixXd dz0 = (weight_bias[1].leftCols(weight_bias[1].cols() - 1).transpose() * dz1).array() * dev_ReLU(hiddernlayers).array(); // 500 x 10 * 10 x B .* 500 x B = 500 x B
        dw = dz0 * images.transpose();                                                                                                      // 500xB * Bx784 = 500x784
        db = dz0.rowwise().sum() / nnparams.batch_size;                                                                                     // 500 x 1

        Eigen::MatrixXd dwb0(weight_bias[0].rows(), weight_bias[0].cols()); // 500x785
        dwb0 << dw, db;

        SGD_update(dwb0, dwb1);
    }

    inline void parallel_col_fill(Eigen::MatrixXd &mat, const Eigen::VectorXd &vec)
    {
        mat = vec.replicate(1, mat.cols());
    }

    inline Eigen::MatrixXd dev_ReLU(const Eigen::MatrixXd &mat)
    {
        return (mat.array() >= 0).cast<double>();
    }

    inline Eigen::MatrixXd ReLU(const Eigen::MatrixXd &hlayer)
    {
        return hlayer.cwiseMax(0);
    }

    inline Eigen::MatrixXd softmax(Eigen::MatrixXd alayer)
    {
        alayer.rowwise() -= alayer.colwise().maxCoeff();
        alayer = alayer.array().exp();
        Eigen::VectorXd val = alayer.colwise().sum();
        for (size_t i = 0; auto coloumref : alayer.colwise())
            coloumref /= val(i++);
        return alayer;
    }

    inline void SGD_update(const Eigen::MatrixXd &dwb0, const Eigen::MatrixXd &dwb1)
    {
        weight_bias[0] -= nnparams.learning_rate * dwb0;
        weight_bias[1] -= nnparams.learning_rate * dwb1;
    }

    Eigen::MatrixXd appended(const Eigen::MatrixXd &blk)
    {
        Eigen::MatrixXd newmat(blk.rows() + 1, blk.cols());
        newmat << blk, Eigen::RowVectorXd::Ones(blk.cols());
        return newmat;
    }

private: // datamembers
    const size_t inputlayersize;
    const size_t output_classes;
    const NeuralNetworkParams nnparams;
    std::array<Eigen::MatrixXd, lay> weight_bias;
    Eigen::MatrixXd hiddernlayers;
    Eigen::MatrixXd activationlayers;
    Eigen::MatrixXd output;
    bool intrainmode;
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
size_t inverse_one_hot(const Eigen::RowVectorXd &label)
{
    return std::distance(label.begin(), std::max_element(label.begin(), label.end()));
}
#endif

#endif