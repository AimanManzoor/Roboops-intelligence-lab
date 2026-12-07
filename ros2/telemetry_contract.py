import math


def validate_message(data):
    required = {
        "message_id",
        "source",
        "temperature_c",
        "humidity_pct"
    }

    if not isinstance(data, dict):
        return False

    if not required.issubset(data):
        return False

    if type(data["message_id"]) is not int or data["message_id"] < 0:
        return False

    if data["source"] != "synthetic_sensor":
        return False

    for field in ["temperature_c", "humidity_pct"]:
        value = data[field]

        if type(value) not in (int, float):
            return False

        try:
            if not math.isfinite(value):
                return False
        except OverflowError:
            return False

    return 0 <= data["humidity_pct"] <= 100
