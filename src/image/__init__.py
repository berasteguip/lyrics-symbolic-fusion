from importlib import import_module

__all__ = [
    "SpectrogramEmotionDataset",
    "build_image_dataloaders",
    "build_image_metadata",
    "prepare_image_data",
    "save_image_splits",
    "split_image_metadata",
]


def __getattr__(name: str):
    if name in __all__:
        dataset_module = import_module(".dataset", __name__)
        return getattr(dataset_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
