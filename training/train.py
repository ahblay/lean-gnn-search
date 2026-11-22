import torch, torch.nn as nn
import numpy as np
import infer

def chooseCandidate(exampleNodes):
    pass

def calculateKernel(A):
    pass

def train(A, E):

    numNodes = A.shape

    sizeOfKernel, filter = calculateKernel()

    myGNN = infer.LeanGNN()

    for _ in range(numNodes - sizeOfKernel):

        candidate = chooseCandidate()

        filtered_A = filter(A, filter, candidate)

        filtered_E = filter(E, filter)

        myGNN.forward(filtered_A, filtered_E, candidate)


        