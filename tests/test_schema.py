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


def test_inclusive_bounds():
    from schema import MAX_SEED

    p = ok({"prompt": "x", "width": 256, "height": 2048, "num_inference_steps": 1,
            "guidance_scale": 0, "seed": MAX_SEED, "max_sequence_length": 1, "quality": 1})
    assert (p.width, p.height, p.seed) == (256, 2048, MAX_SEED)
    ok({"prompt": "x", "num_inference_steps": 100, "guidance_scale": 20, "max_sequence_length": 512, "quality": 100})


def test_just_outside_bounds():
    from schema import MAX_SEED

    for field, value in [("width", 2064), ("num_inference_steps", 0), ("num_inference_steps", 101),
                         ("guidance_scale", 20.01), ("seed", MAX_SEED + 1), ("max_sequence_length", 513),
                         ("quality", 0), ("quality", 101), ("num_images", 0)]:
        assert any(f"{field} must be between" in e for e in errs({"prompt": "x", field: value})), (field, value)


def test_prompt_length_boundary():
    assert ok({"prompt": "a" * 4000}).prompt == "a" * 4000


def test_non_finite_numbers_rejected():
    # The SDK rejects NaN in JSON input; this guards direct handler calls too.
    for value in (float("nan"), float("inf"), float("-inf")):
        assert errs({"prompt": "x", "guidance_scale": value}) == ["guidance_scale must be a finite number"]


def test_output_format_must_be_a_string():
    assert any("output_format must be one of" in e for e in errs({"prompt": "x", "output_format": 1}))


def test_total_pixel_budget():
    from schema import MAX_TOTAL_PIXELS

    ok({"prompt": "x", "num_images": 4})                                # 4 x 1024x1024, verified live
    ok({"prompt": "x", "width": 2048, "height": 2048})                  # one 2048x2048
    ok({"prompt": "x", "width": 1360, "height": 768, "num_images": 4})  # just under
    for raw in ({"width": 2048, "height": 2048, "num_images": 2},
                {"width": 1024, "height": 1040, "num_images": 4}):
        assert errs({"prompt": "x", **raw}) == [
            f"width x height x num_images must be at most {MAX_TOTAL_PIXELS} pixels "
            f"(got {raw['width']}x{raw['height']}x{raw['num_images']}); lower the size or the image count"
        ]


def test_pixel_budget_is_skipped_when_a_side_is_invalid():
    # One clear message per problem: a bad width shouldn't also produce a budget error.
    assert errs({"prompt": "x", "width": 5000, "height": 2048, "num_images": 4}) == [
        "width must be between 256 and 2048"]


def test_sample_request_file_is_valid():
    import json
    from pathlib import Path

    raw = json.loads((Path(__file__).parent.parent / "test_input.json").read_text())
    assert ok(raw["input"]).seed == 42


def test_describe_limits_matches_validation():
    from schema import MAX_TOTAL_PIXELS, describe_limits

    limits = describe_limits()
    assert limits["fields"]["width"] == {"min": 256, "max": 2048, "integer": True, "default": 1024}
    assert limits["fields"]["guidance_scale"]["integer"] is False
    assert limits["fields"]["seed"]["default"] is None
    assert limits["fields"]["output_format"]["choices"] == ["png", "jpeg", "webp"]
    assert limits["max_total_pixels"] == MAX_TOTAL_PIXELS
    assert describe_limits(min_side=32)["fields"]["height"]["min"] == 32
