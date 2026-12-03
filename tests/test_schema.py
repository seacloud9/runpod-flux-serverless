from schema import GenerationParams, parse_input


def ok(raw, **kw) -> GenerationParams:
    params, errors = parse_input(raw, **kw)
    assert errors == [], errors
    assert params is not None
    return params


def errs(raw, **kw) -> list[str]:
    params, errors = parse_input(raw, **kw)
    assert params is None
    return errors


def test_defaults_applied():
    p = ok({"prompt": "  a fox  "})
    assert p.prompt == "a fox"
    assert (p.width, p.height, p.num_inference_steps, p.guidance_scale) == (1024, 1024, 28, 3.5)
    assert p.seed is None and p.num_images == 1 and p.output_format == "png"


def test_all_fields_accepted():
    p = ok({
        "prompt": "x", "width": 768, "height": 1360, "num_inference_steps": 50,
        "guidance_scale": 4, "seed": 0, "num_images": 4, "max_sequence_length": 256,
        "output_format": "JPEG", "quality": 80,
    })
    assert p.guidance_scale == 4.0 and isinstance(p.guidance_scale, float)
    assert p.output_format == "jpeg" and p.seed == 0


def test_seed_null_means_random():
    assert ok({"prompt": "x", "seed": None}).seed is None


def test_input_must_be_object():
    assert errs(None) == ["input must be a JSON object"]
    assert errs(["prompt"]) == ["input must be a JSON object"]


def test_prompt_required_and_non_empty():
    assert any("prompt is required" in e for e in errs({}))
    assert any("prompt is required" in e for e in errs({"prompt": "   "}))
    assert any("prompt is required" in e for e in errs({"prompt": 5}))
    assert any("at most 4000" in e for e in errs({"prompt": "a" * 4001}))


def test_unknown_fields_rejected():
    assert any("unknown input field(s): negative_prompt" in e
               for e in errs({"prompt": "x", "negative_prompt": "y"}))


def test_types_enforced_and_bool_is_not_int():
    assert any("width must be an integer" in e for e in errs({"prompt": "x", "width": 512.0}))
    assert any("num_images must be an integer" in e for e in errs({"prompt": "x", "num_images": True}))
    assert any("guidance_scale must be a number" in e for e in errs({"prompt": "x", "guidance_scale": "3"}))


def test_bounds_and_multiple_of_16():
    assert any("width must be between 256 and 2048" in e for e in errs({"prompt": "x", "width": 128}))
    assert any("height must be a multiple of 16" in e for e in errs({"prompt": "x", "height": 1000}))
    assert any("num_images must be between 1 and 4" in e for e in errs({"prompt": "x", "num_images": 5}))
    assert any("seed must be between" in e for e in errs({"prompt": "x", "seed": -1}))
    assert any("output_format must be one of" in e for e in errs({"prompt": "x", "output_format": "gif"}))


def test_min_side_override_for_tiny_model():
    assert errs({"prompt": "x", "width": 64})
    assert ok({"prompt": "x", "width": 64, "height": 64}, min_side=32).width == 64


def test_reports_every_error_at_once():
    assert len(errs({"width": 7, "steps": 3})) == 3  # unknown field, missing prompt, width
