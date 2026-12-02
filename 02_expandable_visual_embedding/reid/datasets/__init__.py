from .market1501 import Market1501


def create(name, root, *args, **kwargs):
    if name != 'market1501':
        raise KeyError("Unknown dataset: {}".format(name))
    return Market1501(root, *args, **kwargs)
