import json
import runpy
import sys
from pathlib import Path
from typing import cast

import torch

from laygen.common.testing import assert_layout_output_schema
from laygen.modeling_outputs import LayoutGenerationOutput
from ltnet import (
    LayoutObject,
    LayoutRelation,
    LTNetConfig,
    LTNetForLayoutGeneration,
    LTNetPipeline,
    LTNetProcessor,
    LTNetRelationTokenizer,
)
from ltnet.conversion import _split_vocab


def build_pipeline():
    processor = LTNetProcessor.from_config(
        id2label={0: "__image__", 1: "person", 2: "table"},
        relation_id2label={1: "left of"},
        max_sequence_length=8,
    )
    config = LTNetConfig(
        vocab_size=processor.tokenizer.vocab_size,
        obj_classes_size=8,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        max_sequence_length=8,
        id2label=processor.id2label,
        relation_id2label=processor.relation_id2label,
    )
    return LTNetPipeline(
        model=LTNetForLayoutGeneration(config),
        processor=processor,
    )


def build_stochastic_pipeline():
    processor = LTNetProcessor.from_config(
        id2label={0: "__image__", 1: "person", 2: "table"},
        relation_id2label={1: "left of"},
        max_sequence_length=8,
    )
    config = LTNetConfig(
        vocab_size=processor.tokenizer.vocab_size,
        obj_classes_size=8,
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=4,
        dropout=0.0,
        max_sequence_length=8,
        decoder_greedy=False,
        id2label=processor.id2label,
        relation_id2label=processor.relation_id2label,
    )
    return LTNetPipeline(
        model=LTNetForLayoutGeneration(config),
        processor=processor,
    )


def test_pipeline_returns_common_schema():
    pipe = build_pipeline()
    output = pipe(
        objects=[
            LayoutObject(id="a", label="person"),
            LayoutObject(id="b", label="table"),
        ],
        relations=[LayoutRelation(subject="a", predicate="left of", object="b")],
        generator=torch.Generator().manual_seed(1),
        seed=999,
    )

    assert_layout_output_schema(output, batch_size=1)
    assert output.mask.any()


def test_pipeline_output_type_dict():
    pipe = build_pipeline()
    output = pipe(
        objects=[LayoutObject(id="a", label="person")],
        output_type="dict",
    )

    assert set(output) >= {"bbox", "labels", "mask", "id2label"}


def test_pipeline_rejects_denormalized_output():
    pipe = build_pipeline()

    try:
        pipe(objects=[LayoutObject(id="a", label="person")], normalized=False)
    except ValueError as exc:
        assert "normalized boxes only" in str(exc)
    else:
        raise AssertionError("expected normalized output error")


def test_pipeline_save_pretrained_round_trip(tmp_path):
    pipe = build_pipeline()
    pipe.save_pretrained(tmp_path)

    loaded = LTNetPipeline.from_pretrained(tmp_path, local_files_only=True)
    output = loaded(objects=[LayoutObject(id="a", label="person")])

    assert_layout_output_schema(cast(LayoutGenerationOutput, output), batch_size=1)


def test_smoke_script_loads_checkpoints_with_original_vocab(
    tmp_path, monkeypatch, capsys
):
    original_vocab = {
        0: "[PAD]",
        1: "[CLS]",
        2: "[SEP]",
        3: "[MASK]",
        4: "__image__",
        5: "person",
        6: "__in_image__",
        7: "left of",
    }
    id2label, relation_id2label, object_ids, relation_ids = _split_vocab(original_vocab)
    checkpoint_paths = []

    for dataset_name in ("coco", "vg_msdn"):
        vocab_path = tmp_path / f"{dataset_name}_vocab.json"
        vocab_path.write_text(
            json.dumps({str(key): value for key, value in original_vocab.items()})
        )
        processor = LTNetProcessor(
            tokenizer=LTNetRelationTokenizer(
                vocab_file=str(vocab_path),
                object_token_ids=object_ids,
                relation_token_ids=relation_ids,
            ),
            dataset_name=dataset_name,
            max_sequence_length=8,
            id2label=id2label,
            relation_id2label=relation_id2label,
        )
        config = LTNetConfig(
            dataset_name=dataset_name,
            vocab_size=len(original_vocab),
            obj_classes_size=8,
            hidden_size=32,
            num_hidden_layers=1,
            num_attention_heads=4,
            max_sequence_length=8,
            id2label=id2label,
            relation_id2label=relation_id2label,
        )
        pipeline = LTNetPipeline(
            model=LTNetForLayoutGeneration(config),
            processor=processor,
        )
        checkpoint_path = tmp_path / dataset_name
        pipeline.save_pretrained(checkpoint_path)
        checkpoint_paths.append(checkpoint_path)

    script_path = (
        Path(__file__).resolve().parents[3]
        / "models"
        / "ltnet"
        / "scripts"
        / "smoke_from_pretrained.py"
    )
    arguments = [str(script_path)]
    for checkpoint_path in checkpoint_paths:
        arguments.extend(("--path", str(checkpoint_path)))
    monkeypatch.setattr(sys, "argv", arguments)

    runpy.run_path(str(script_path), run_name="__main__")

    output = capsys.readouterr().out
    assert "coco" in output
    assert "vg_msdn" in output


def test_pipeline_runs_model_in_eval_mode_during_generation(monkeypatch):
    pipe = build_pipeline()
    pipe.model.train()
    original_generate = pipe.model._generate_boxes

    def wrapped_generate(*args, **kwargs):
        assert pipe.model.training is False
        return original_generate(*args, **kwargs)

    monkeypatch.setattr(pipe.model, "_generate_boxes", wrapped_generate)
    pipe(objects=[LayoutObject(id="a", label="person")])

    assert pipe.model.training is True


def test_pipeline_generator_reproducibility_and_seed_variation():
    pipe = build_stochastic_pipeline()
    objects = [
        LayoutObject(id="a", label="person"),
        LayoutObject(id="b", label="table"),
    ]
    relations = [LayoutRelation(subject="a", predicate="left of", object="b")]

    first = cast(
        LayoutGenerationOutput,
        pipe(
            objects=objects,
            relations=relations,
            generator=torch.Generator().manual_seed(123),
        ),
    )
    second = cast(
        LayoutGenerationOutput,
        pipe(
            objects=objects,
            relations=relations,
            generator=torch.Generator().manual_seed(123),
        ),
    )
    different = cast(
        LayoutGenerationOutput,
        pipe(objects=objects, relations=relations, seed=456),
    )

    first_bbox = cast(torch.Tensor, first.bbox)
    second_bbox = cast(torch.Tensor, second.bbox)
    different_bbox = cast(torch.Tensor, different.bbox)
    assert torch.equal(first_bbox, second_bbox)
    assert not torch.equal(first_bbox, different_bbox)
