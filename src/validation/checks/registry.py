"""Small, read-only comparisons. No registration imports a producer."""

CHECKS = {}


def _register(kind, method, exact=False):
    def declare(observable, unit, formula):
        def register(func):
            if func.__name__ in CHECKS:
                raise ValueError(f"Duplicate check for {func.__name__}")
            CHECKS[func.__name__] = (
                observable,
                unit,
                method,
                formula,
                func,
                kind,
                exact,
            )
            return func

        return register

    return declare


reduction = _register("same_input_independent_reduction", "input reduction")
identity = _register("result_identity", "result consistency")
discrete = _register("discrete_check", "discrete invariant", True)
contract = _register("contract", "workflow or metadata contract", True)
