from cadense.utils import int_to_short_string, short_string_to_int


def chain_id_to_int(input):
    return short_string_to_int(input)


def int_to_chain_id(input):
    return int_to_short_string(input)
