#ifndef CROSSENTROPY_HPP
#define CROSSENTROPY_HPP


#pragma once
#include <Eigen/Dense>

class crossEntropy 
{
public:
    crossEntropy(){}
    
    Eigen::MatrixXd forward(Eigen::MatrixXd prediction, Eigen::MatrixXd actual) 
    {
        this->input = prediction; 
        return -(actual.array() * prediction.array().log()).colwise().sum();
    }

    Eigen::MatrixXd backward(Eigen::MatrixXd actual)
    {
        return input - actual;
    }

    ~crossEntropy(){}

private:
    Eigen::MatrixXd input;
};

#endif