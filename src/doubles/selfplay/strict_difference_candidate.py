"""Isolated candidate: inline leaf comparisons, retaining strict first difference.

The frozen checker is unchanged. No equality/identity shortcut is allowed:
Python equality alone would hide bool/int differences inside a JSON container.
"""


def difference(a, b, path=''):
    if type(a) != type(b):
        return (path, a, b)
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return (path + '.keys', list(a), list(b))
        for key in a:
            x, y = a[key], b[key]
            if type(x) != type(y):
                return (path + '.' + str(key), x, y)
            if isinstance(x, (dict, list)):
                delta = difference(x, y)
                if delta:
                    return (path + '.' + str(key) + delta[0], delta[1], delta[2])
            elif x != y:
                return (path + '.' + str(key), x, y)
    elif isinstance(a, list):
        if len(a) != len(b):
            return (path + '.length', len(a), len(b))
        for index, (x, y) in enumerate(zip(a, b)):
            if type(x) != type(y):
                return (path + '.' + str(index), x, y)
            if isinstance(x, (dict, list)):
                delta = difference(x, y)
                if delta:
                    return (path + '.' + str(index) + delta[0], delta[1], delta[2])
            elif x != y:
                return (path + '.' + str(index), x, y)
    elif a != b:
        return (path, a, b)
