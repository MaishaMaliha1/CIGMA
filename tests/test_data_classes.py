from cigma.data import CIFAR10_CLASSES
def test_cifar10_names(): assert len(CIFAR10_CLASSES)==10 and CIFAR10_CLASSES[3]=='cat'
