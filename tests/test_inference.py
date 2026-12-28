import csv
import inspect
import itertools
import os
import pathlib
import shutil
import string
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
import rich
import typer
from hypothesis import given
from hypothesis import strategies
from hypothesis import strategies as st
from hypothesis.core import given
from rich.table import Column
from toolz import itertoolz

from flyswot import cli_inference
from flyswot import inference

# flake8: noqa

text_strategy = st.text(string.ascii_letters, min_size=1)


def test__image_prediction_item_raises_error_when_too_few_params():
    """It raises Typerror when passed too few items"""
    with pytest.raises(TypeError):
        item = inference.ImagePredictionArgmaxItem("A")


def test_image_prediction_items_match(tmp_path):
    im_path = tmp_path / "image.tif"
    label = "flysheet"
    confidence = 0.9
    item = inference.ImagePredictionArgmaxItem(im_path, label, confidence)
    assert item.path == im_path
    assert item.predicted_label == "flysheet"
    assert item.confidence == 0.9
    assert type(item.path) == pathlib.PosixPath or pathlib.WindowsPath
    assert type(item.confidence) == float


@pytest.fixture(scope="session")
def imfile(tmpdir_factory):
    image_dir = tmpdir_factory.mktemp("images")
    imfile = image_dir.join("image1.tif")
    imfile.ensure()
    return imfile


@given(confidence=st.floats(max_value=100.0), label=text_strategy)
def test_image_prediction_item(confidence, label, imfile: Any):
    item = inference.ImagePredictionArgmaxItem(imfile, label, confidence)
    assert item.path == imfile
    assert item.predicted_label == label
    assert item.confidence == confidence
    assert type(item.confidence) == float


@given(confidence=st.floats(max_value=100.0), label=text_strategy)
def test_multi_image_prediction_item(confidence, label, imfile: Any):
    item = inference.MultiLabelImagePredictionItem(imfile, [{confidence: label}, {confidence: label}])
    assert item.path == imfile
    assert type(item.predictions) == list
    assert type(item.predictions[0]) == dict


@given(confidence=st.floats(max_value=100.0), label=text_strategy)
def test_prediction_batch(confidence: float, label: str, imfile: Any):
    item = inference.ImagePredictionArgmaxItem(imfile, label, confidence)
    item2 = inference.ImagePredictionArgmaxItem(imfile, label, confidence)
    batch = inference.PredictionBatch([item, item2])
    assert batch.batch_labels
    assert len(list(batch.batch_labels)) == 2
    assert hasattr(batch.batch_labels, "__next__")


@given(
    confidence=st.floats(min_value=0.0, max_value=100.0),
    label=text_strategy,
)
def test_multi_prediction_batch(confidence: float, label: str, imfile: Any):
    item = inference.MultiLabelImagePredictionItem(imfile, [{confidence: label}, {confidence: label}])
    item2 = inference.MultiLabelImagePredictionItem(imfile, [{confidence: label}, {confidence: label}])
    batch = inference.MultiPredictionBatch([item, item2])
    assert batch.batch
    assert type(batch.batch) == list
    assert type(batch.batch[0]) == inference.MultiLabelImagePredictionItem
    assert batch.batch_labels
    assert len(list(batch.batch_labels)) == 2
    assert hasattr(batch.batch_labels, "__next__")


FIXTURE_DIR = os.path.join(
    os.path.dirname(os.path.realpath(__file__)),
    "test_files",
)


MODEL_ID = "flyswot/convnext-tiny-224_flyswot"


@pytest.mark.datafiles(os.path.join(FIXTURE_DIR, "fly_fse.jpg"))
def test_try_predict_batch(datafiles, tmp_path) -> None:
    session = cli_inference.HuggingFaceInferenceSession(MODEL_ID)
    files = list(Path(datafiles).rglob("*.jpg"))
    batch, bad_batch = cli_inference.try_predict_batch(files, session, bs=1)
    assert files
    assert bad_batch is False
    assert batch
    assert isinstance(batch, (inference.MultiPredictionBatch, inference.PredictionBatch))


@pytest.mark.datafiles(os.path.join(FIXTURE_DIR, "corrupt_image.jpg"))
def test_try_predict_batch_with_corrupt_image(datafiles, tmp_path) -> None:
    session = cli_inference.HuggingFaceInferenceSession(MODEL_ID)
    files = list(Path(datafiles).rglob("*.jpg"))
    batch, bad_batch = cli_inference.try_predict_batch(files, session, bs=1)
    assert files
    assert bad_batch is True
    assert isinstance(batch, list)


@pytest.mark.datafiles(os.path.join(FIXTURE_DIR, "fly_fse.jpg"))
def test_predict_files(datafiles, tmp_path) -> None:
    session = cli_inference.HuggingFaceInferenceSession(MODEL_ID)
    files = list(Path(datafiles).rglob("*.jpg"))
    tmp_csv = tmp_path / "test.csv"
    corrupt_images, images_checked = cli_inference.predict_files(files, session, 1, tmp_csv)
    assert not corrupt_images
    assert images_checked == 1


@pytest.mark.datafiles(FIXTURE_DIR)
def test_predict_files_with_corrupt_image(datafiles, tmp_path, tmpdir_factory) -> None:
    image_dir = tmpdir_factory.mktemp("images")
    session = cli_inference.HuggingFaceInferenceSession(MODEL_ID)
    files = list(Path(datafiles).rglob("*.jpg"))
    for file, i in itertools.product(files, range(10)):
        im_file = image_dir / f"{file.name}_{i}.jpg"
        shutil.copyfile(file, im_file)

    files = list(Path(image_dir).rglob("*.jpg"))
    files = sorted(files, reverse=True)  # temporary sorting to make sure first image isn't corrupt
    assert len(files) == 20
    assert files[0].name.startswith("fly_fse")
    tmp_csv = tmp_path / "test.csv"
    # good batch
    corrupt_images, images_checked = cli_inference.predict_files(files, session, 1, tmp_csv)
    # # bad batch
    # corrupt_images, images_checked = inference.predict_files(
    #     [files[1]], session, 1, tmp_csv
    # )
    assert corrupt_images
    assert images_checked == 20


@pytest.mark.datafiles(
    os.path.join(
        FIXTURE_DIR,
        "fly_fse.jpg",
    )
)
def test_predict_directory(datafiles, tmp_path) -> None:
    cli_inference.predict_directory(
        datafiles,
        tmp_path,
        pattern="fse",
        bs=1,
        image_formats=[".jpg"],
        model_id="flyswot/convnext-tiny-224_flyswot",
    )
    csv_file = list(tmp_path.rglob("*.csv"))
    assert csv_file
    with open(csv_file[0], newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        for row in reader:
            assert row["path"]
            assert row["directory"]
        columns = defaultdict(list)
    with open(csv_file[0], newline="") as csvfile:
        reader = csv.DictReader(csvfile)

        for row in reader:
            for k, v in row.items():
                columns[k].append(v)
        assert any("prediction" in k for k in columns)
        labels = [columns[k] for k in columns if "prediction" in k]
        confidences = [columns[k] for k in columns if "confidence" in k]
        # check all labels are strings
        assert all(map(lambda x: isinstance(x, str), (itertoolz.concat(labels))))
        # check all confidences can be cast to float
        assert all(
            map(
                lambda x: isinstance(x, float),
                map(lambda x: float(x), (itertoolz.concat(confidences))),
            )
        )


def test_csv_header():
    with pytest.raises(NotImplementedError):
        cli_inference.create_csv_header("string", Path("."))


def test_csv_header_multi(tmp_path):
    prediction = inference.MultiLabelImagePredictionItem(Path("."), [{0.8: "label"}])
    batch = inference.MultiPredictionBatch([prediction, prediction])
    csv_fname = tmp_path / "test.csv"
    cli_inference.create_csv_header(batch, csv_fname)
    with open(csv_fname, "r") as f:
        reader = csv.DictReader(f)
        list_of_column_names = list(reader.fieldnames)
    assert "path" in list_of_column_names
    assert "directory" in list_of_column_names


def test_csv_header_single(tmp_path):
    predicton = inference.ImagePredictionArgmaxItem(Path("."), "label", 0.6)
    batch = inference.PredictionBatch([predicton])
    csv_fname = tmp_path / "test.csv"
    cli_inference.create_csv_header(batch, csv_fname)
    with open(csv_fname, "r") as f:
        reader = csv.DictReader(f)
        list_of_column_names = list(reader.fieldnames)
    assert "path" in list_of_column_names
    assert "directory" in list_of_column_names
    assert "confidence" in list_of_column_names


def test_csv_batch():
    with pytest.raises(NotImplementedError):
        cli_inference.write_batch_preds_to_csv("string", Path("."))


def test_csv_batch_single(tmp_path):
    predicton = inference.ImagePredictionArgmaxItem(Path("."), "label", 0.6)
    batch = inference.PredictionBatch([predicton])
    csv_fname = tmp_path / "test.csv"
    cli_inference.write_batch_preds_to_csv(batch, csv_fname)
    with open(csv_fname, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            assert "label" in row


@given(
    strategies.lists(text_strategy, min_size=2),
    text_strategy,
)
def test_print_table(labels, title):
    table = cli_inference.print_table(labels, title, print=False)
    assert isinstance(table, rich.table.Table)
    assert table.title == title
    unique = itertoolz.count(itertoolz.unique(labels))
    assert table.row_count == unique + 1
    assert all(label in getattr(itertoolz.first(table.columns), "_cells") for label in labels)
    table = cli_inference.print_table(labels, title, print=True)


@given(strategies.lists(text_strategy, min_size=1))
def test_check_files(l):
    cli_inference.check_files(l, "fse", Path("."))


def test_check_files_emopty():
    with pytest.raises(typer.Exit):
        cli_inference.check_files([], "fse", Path("."))


def test_make_layout():
    layout = cli_inference.make_layout()
    assert layout
    assert isinstance(layout, rich.layout.Layout)

    session = cli_inference.HuggingFaceInferenceSession("davanstrien/deit_flyswot")
    assert session
    assert isinstance(session, cli_inference.HuggingFaceInferenceSession)


def test_file_summary_markdown():
    output = cli_inference.create_file_summary_markdown("fs", 3, Path("."), ".jpg")
    assert output
    assert isinstance(output, rich.panel.Panel)
    output = cli_inference.create_file_summary_markdown("fs", 3, Path("."), [".jpg", ".png"])


def test_cached_model_snapshot_skips_when_offline_and_missing(monkeypatch, cached_model_snapshot) -> None:
    import huggingface_hub
    from huggingface_hub.utils import LocalEntryNotFoundError

    def _raise_missing(repo_id: str, *, local_files_only: bool = False) -> str:
        assert local_files_only is True
        raise LocalEntryNotFoundError("not cached")

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _raise_missing)
    with pytest.raises(pytest.skip.Exception):
        cached_model_snapshot(MODEL_ID)


@pytest.mark.parametrize("offline_value", ["0", None])
def test_cached_model_snapshot_reraises_when_online(monkeypatch, cached_model_snapshot, offline_value) -> None:
    import huggingface_hub
    from huggingface_hub.utils import LocalEntryNotFoundError

    def _raise_missing(repo_id: str, *, local_files_only: bool = False) -> str:
        assert local_files_only is False
        raise LocalEntryNotFoundError("network error")

    if offline_value is None:
        monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    else:
        monkeypatch.setenv("HF_HUB_OFFLINE", offline_value)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", _raise_missing)
    with pytest.raises(LocalEntryNotFoundError):
        cached_model_snapshot(MODEL_ID)


@pytest.mark.integration
@pytest.mark.datafiles(os.path.join(FIXTURE_DIR, "fly_fse.jpg"))
def test_huggingface_inference_session_integration(datafiles, cached_model_snapshot) -> None:
    snapshot_path = cached_model_snapshot(MODEL_ID)
    session = cli_inference.HuggingFaceInferenceSession(snapshot_path)
    files = list(Path(datafiles).rglob("*.jpg"))
    batch, bad_batch = cli_inference.try_predict_batch(files, session, bs=1)
    assert files
    assert bad_batch is False
    assert isinstance(batch, inference.MultiPredictionBatch)
    assert len(batch.batch) == 1
