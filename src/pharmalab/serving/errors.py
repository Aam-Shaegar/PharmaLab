class InvalidInput(ValueError):
    pass


class UnknownModel(LookupError):
    pass


class UnsupportedOperation(Exception):
    pass


class InvalidRelease(ValueError):
    pass


class ModelNotReady(RuntimeError):
    pass
