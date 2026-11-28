from types import SimpleNamespace

from experiment.profile_adapter import CacheSnapshot, TransformersProfileAdapter


class Tensor:
    device = "cuda"
    dtype = "float16"
    numel_value = 4
    element_size_value = 2

    def numel(self):
        return self.numel_value

    def element_size(self):
        return self.element_size_value

    def storage(self):
        return self

    def data_ptr(self):
        return 7

    def storage_offset(self):
        return 0

    def storage_type(self):
        return type(self)


def test_storage_views_count_once():
    adapter = TransformersProfileAdapter.__new__(TransformersProfileAdapter)
    snapshot = adapter.snapshot_cache(((Tensor(), Tensor()), (Tensor(), Tensor())))
    assert snapshot.cuda_storage_bytes == 8
    assert snapshot.complete is True


def test_unknown_cache_component_is_unavailable():
    adapter = TransformersProfileAdapter.__new__(TransformersProfileAdapter)
    snapshot = adapter.snapshot_cache((object(),))
    assert snapshot.complete is False
    assert snapshot.missing_components
