from collections import OrderedDict

import mindspore
from mindspore import nn, ops


class UNet(nn.Cell):
    ############################################################################
    # TODO: Put your code here

    # Implement UNet and try more models
    # Hint: don't forget the last sigmoid layer
    ############################################################################
    pass


if __name__ == '__main__':
    net = UNet()
    x = mindspore.ops.randn((4, 3, 32, 32), seed=None)
    y = net(x)
    print(y.shape)
    print(y)
