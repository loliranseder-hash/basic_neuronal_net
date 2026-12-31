import numpy as np
import scipy as sp

class neuralNetwork:

    def __init__(self, inputnodes, hiddennodes, outputnodes, learningrate):
        # set number of nodes for input layer, output layer, hidden layer and the learning rate

        self.inodes = inputnodes
        self.hnodes = hiddennodes
        self.onodes = outputnodes
        self.lrate = learningrate

        # Initialize the weights for the layers, dimension of wih is h x i, dimension of who is o x h
        # Initialize values with a normal distribution with mean = 0 and sigma = 1/sqrt(number of nodes of output layer) 
        self.wih = np.random.normal(0.0, pow(self.hnodes,-0.5),(self.hnodes, self.inodes))
        self.who = np.random.normal(0.0, pow(self.onodes,-0.5),(self.onodes, self.hnodes))

        self.activation_function = lambda x: sp.sepcial.explit(x)


    def train():
        pass

    def query(self, inputs_list):

        inputs = np.array(inputs_list,ndmin = 2).T
        hidden_inputs = np.dot(self.wih,inputs)
        hidden_outputs = self.activation_function(hidden_inputs)
        final_inputs = np.dot(self.who, hidden_outputs)
        final_outputs = self.activation_function(final_inputs)

        return final_outputs
