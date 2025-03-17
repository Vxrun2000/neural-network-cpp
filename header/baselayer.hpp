#ifndef BASELAYER_HPP
#define BASELAYER_HPP


#pragma once
#include <Eigen/Dense>

class baselayer
{
public:
    baselayer(){}
    virtual Eigen::MatrixXd forward(Eigen::MatrixXd) = 0;
    virtual Eigen::MatrixXd backward(Eigen::MatrixXd) = 0;
    ~baselayer(){}
};

#endif