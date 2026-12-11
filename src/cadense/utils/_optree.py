import optree
import tensordict


def tensorclass_register_optree_node(cls):
    assert tensordict.is_tensorclass(cls)

    data_fields = list(cls.__dataclass_fields__.keys())
    metadata_fields = ["batch_size", "device", "names"]

    def _iterate_cls(_x) -> tuple[list, list]:
        data_iterable = [getattr(_x, k) for k in data_fields]
        metadata_iterable = [getattr(_x, k) for k in metadata_fields]
        return (data_iterable, metadata_iterable)

    def _iterable_to_cls(meta, data):
        meta_args = tuple(zip(metadata_fields, meta))
        data_args = tuple(zip(data_fields, data))
        kwargs = dict(meta_args + data_args)
        batch_ndim = len(kwargs["batch_size"])
        kwargs["batch_size"] = data[0].shape[:batch_ndim]  # allow mapped function to change batch size
        return cls(**kwargs)

    optree.register_pytree_node(cls, _iterate_cls, _iterable_to_cls, namespace="tensordict")

    return cls
