# Neural Network from Scratch in C++

A fully connected neural network implemented in **C++** for handwritten-digit classification on the MNIST dataset.

The project focuses on implementing the core components of neural-network training and inference without relying on high-level deep-learning frameworks.

## Project Overview

The implementation covers the pipeline required to train and evaluate a fully connected neural network:

* Reading MNIST image and label data
* Representing numerical data using tensor structures
* Matrix-vector operations
* Forward propagation
* Activation functions
* Loss computation
* Backpropagation
* Parameter updates
* Training and inference
* Configuration-driven execution

The project was developed as part of the **Advanced Programming Techniques** coursework during my M.Sc. studies.

## Technical Stack

* C++
* CMake
* Shell scripting
* Python for result comparison/reference
* Git / CI workflow

## Repository Structure

```text
neural-network-cpp/
├── implementation/      # Neural-network implementation
├── header/              # Header files
├── src/                 # Core tensor / numerical utilities
├── mnist-configs/       # Network and training configurations
├── mnist-datasets/      # MNIST data used for testing
├── expected-results/    # Reference outputs
├── pytorch/             # Reference implementation / comparison
├── CMakeLists.txt
└── build.sh
```

## Learning Objectives

This project provided practical experience with:

* Implementing machine-learning algorithms at a lower abstraction level
* Translating neural-network mathematics into C++
* Numerical data structures and matrix operations
* Debugging training and inference pipelines
* Build automation using CMake
* Reproducible command-line execution

## Academic Context

This repository originates from a university programming project.

Some infrastructure, datasets, interfaces, and reference utilities were provided as part of the coursework. The neural-network implementation was developed within that framework.

## Note

The purpose of this repository is primarily educational and demonstrates the implementation of neural-network fundamentals in C++ rather than the use of production deep-learning libraries.
