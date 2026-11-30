import math


def make_json_safe(value):
    """
    Convert non-finite floating-point values into
    explicit strings for diagnostic persistence.
    """

    if isinstance(value, float):

        if math.isnan(value):
            return "NaN"

        if math.isinf(value):
            return (
                "Infinity"
                if value > 0
                else "-Infinity"
            )

        return value

    if isinstance(value, dict):

        return {
            key: make_json_safe(item)
            for key, item in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            make_json_safe(item)
            for item in value
        ]

    return value