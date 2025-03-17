#pragma once
#include <Eigen/Dense>
class baselayer
{
    public:
    baselayer();
    Eigen::MatrixXd forward() = 0;
    Eigen::MatrixXd backward() = 0;
};
