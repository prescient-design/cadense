from pandas.api.types import is_file_like


def read_filepath_or_buffer(filepath_or_buffer):
    if is_file_like(filepath_or_buffer):
        return filepath_or_buffer.read()
    else:
        with open(filepath_or_buffer) as f:
            return f.read()
