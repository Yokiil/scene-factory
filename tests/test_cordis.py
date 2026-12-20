"""Tests for the Cordis reversible plugin microkernel and admission/exit governance."""

from __future__ import annotations

from pathlib import Path

from scene_factory.cordis import (
    CordisContext,
    PluginMeta,
    apply_cordis_config,
    load_cordis_config,
)


def test_reversible_mount_hot_reload_and_unmount() -> None:
    ctx = CordisContext()
    log: list[str] = []

    def p1(scope, cfg):
        tag = cfg.get("tag", "v1")
        scope.on_prompt(lambda _state: f"prompt:{tag}")
        scope.effect(lambda: log.append(f"disposed:{tag}"))

    meta = PluginMeta(
        name="demo",
        kind="prompt_injection",
        purpose="guide prompt",
        added_for_model="test-model",
        exit_criteria="remove when model improves",
    )
    ctx.mount(p1, meta, {"tag": "v1"})
    assert ctx.collect_prompt_sections({}) == ["prompt:v1"]
    assert ctx.mounted_names() == ["demo"]

    # Hot-reload disposes previous effects cleanly before mounting new ones.
    ctx.mount(p1, meta, {"tag": "v2"})
    assert log == ["disposed:v1"]
    assert ctx.collect_prompt_sections({}) == ["prompt:v2"]

    # Unmounting completely retires the plugin with zero leftover hooks.
    assert ctx.unmount("demo") is True
    assert ctx.unmount("demo") is False
    assert log == ["disposed:v1", "disposed:v2"]
    assert ctx.collect_prompt_sections({}) == []
    assert ctx.snapshot() == []


def test_config_admission_exit_and_naked_disable_all() -> None:
    config_path = Path("config/cordis.toml")
    decls = load_cordis_config(config_path)
    assert len(decls) >= 2
    assert all("exit_criteria" in item and "added_for_model" in item for item in decls)

    ctx = CordisContext()
    statuses = apply_cordis_config(ctx, config_path)
    assert any(s["name"] == "mjcf_prompt_hints" and s["status"] == "mounted" for s in statuses)
    assert ctx.collect_prompt_sections({"has_images": True})

    # Passing disable_all=True cleanly strips every plugin for naked LLM benchmarking.
    apply_cordis_config(ctx, config_path, disable_all=True)
    assert ctx.mounted_names() == []
    assert ctx.collect_prompt_sections({"has_images": True}) == []


def test_xml_guard_advise_vs_traversal_block() -> None:
    ctx = CordisContext()
    apply_cordis_config(ctx, Path("config/cordis.toml"))

    # Malformed XML in advise mode emits guidance hint instead of welding a hard block.
    _, hints, blocked = ctx.run_before_tool("write_xml", {"xml": "<mujoco><broken>"}, {})
    assert blocked is None
    assert hints and "XML syntax error" in hints[0]

    # Path traversal in external file attributes is blocked on both write_xml and edit_xml.
    bad_xml = '<mujoco><asset><mesh name="m" file="../../etc/passwd"/></asset></mujoco>'
    _, _, blocked = ctx.run_before_tool("write_xml", {"xml": bad_xml}, {})
    assert blocked is not None and "disallowed" in blocked

    base_xml = '<mujoco><asset><mesh name="m" vertex="0 0 0 1 0 0 0 1 0"/></asset><worldbody/></mujoco>'
    _, _, blocked_edit = ctx.run_before_tool(
        "edit_xml",
        {"old_text": 'vertex="0 0 0 1 0 0 0 1 0"', "new_text": 'file="C:/Windows/win.ini"'},
        {"xml": base_xml},
    )
    assert blocked_edit is not None and "disallowed" in blocked_edit


def test_prompt_hints_mode_aware_and_spatial_hint_edit_and_sspace() -> None:
    from scene_factory.cordis.plugins.spatial_check import plugin as spatial_plugin

    ctx = CordisContext()
    apply_cordis_config(ctx, Path("config/cordis.toml"))

    naked_prompt = "\n".join(ctx.collect_prompt_sections({"mode": "naked", "has_images": True}))
    assert "verify_xml" not in naked_prompt
    assert "search_assets" not in naked_prompt
    assert "edit_object" not in naked_prompt
    assert "configure_camera" not in naked_prompt
    assert "<worldbody>" in naked_prompt
    assert "texrepeat" in naked_prompt

    full_prompt = "\n".join(ctx.collect_prompt_sections({"mode": "full", "has_images": True}))
    assert "verify_xml" in full_prompt
    assert "search_assets" in full_prompt
    assert "edit_object" in full_prompt
    assert "material_crop" in full_prompt
    assert "bbox_norm" in full_prompt

    # Mount xml_spatial_hint and verify it triggers after edit_xml, edit_object, settle_scene,
    # and configure_camera, and enriches verify_xml with S-Space order.
    ctx.mount(
        spatial_plugin,
        PluginMeta(name="xml_spatial_hint", kind="tool_hook", purpose="zero-render spatial check"),
    )
    colliding_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
      <body name="left_box" pos="0 0 0.05"><freejoint/><geom type="box" size="0.06 0.06 0.05"/></body>
      <body name="right_box" pos="0.05 0 0.05"><freejoint/><geom type="box" size="0.06 0.06 0.05"/></body>
    </worldbody></mujoco>"""
    after_edit = ctx.run_after_tool(
        "edit_xml",
        {"old_text": "a", "new_text": "b"},
        {"ok": True},
        {"xml": colliding_xml, "has_images": True},
    )
    assert any("analytical collision" in h for h in after_edit.get("advisory_hints", []))
    assert after_edit["camera_sspace_order"]["left_to_right"] == ["left_box", "right_box"]

    after_move = ctx.run_after_tool(
        "edit_object",
        {"name": "right_box", "action": "move", "delta_m": [-0.05, 0.0, 0.0]},
        {"ok": True, "affected": ["right_box"]},
        {"xml": colliding_xml, "has_images": False},
    )
    assert any("analytical collision" in h for h in after_move.get("advisory_hints", []))

    after_settle = ctx.run_after_tool(
        "settle_scene",
        {"steps": 120},
        {"ok": True},
        {"xml": colliding_xml, "has_images": False},
    )
    assert any("analytical collision" in h for h in after_settle.get("advisory_hints", []))

    clean_xml = """<mujoco><worldbody>
      <geom type="plane" pos="0 0 0" size="3 3 0.05"/>
      <camera name="cam_overview" pos="0 -1.5 0.8" xyaxes="1 0 0 0 0.45 0.89"/>
      <body name="left_box" pos="-0.15 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
      <body name="right_box" pos="0.15 0 0.05"><freejoint/><geom type="box" size="0.05 0.05 0.05"/></body>
    </worldbody></mujoco>"""
    after_cam = ctx.run_after_tool(
        "configure_camera",
        {"name": "cam_overview", "preset": "front"},
        {"ok": True, "camera": "cam_overview"},
        {"xml": clean_xml, "has_images": False},
    )
    assert after_cam["camera_sspace_order"]["left_to_right"] == ["left_box", "right_box"]

    ver_enriched = ctx.run_after_verify(colliding_xml, {"compiled": True})
    assert ver_enriched["camera_sspace_order"]["left_to_right"] == ["left_box", "right_box"]


def test_cordis_hook_exception_isolation() -> None:
    ctx = CordisContext()

    def faulty_plugin(scope, _cfg):
        def _bad_prompt(_state):
            raise RuntimeError("prompt boom")

        def _bad_before(_tool, _args, _state):
            raise RuntimeError("before boom")

        def _bad_after(_tool, _args, _res, _state):
            raise RuntimeError("after boom")

        def _bad_verify(_xml, _rep):
            raise RuntimeError("verify boom")

        scope.on_prompt(_bad_prompt)
        scope.on_before_tool(_bad_before)
        scope.on_after_tool(_bad_after)
        scope.on_after_verify(_bad_verify)

    def healthy_plugin(scope, _cfg):
        scope.on_prompt(lambda _state: "healthy prompt")
        scope.on_before_tool(lambda _t, _a, _s: {"hint": "healthy before"})
        scope.on_after_tool(lambda _t, _a, res, _s: {**res, "healthy_after": True})
        scope.on_after_verify(lambda _x, rep: {**rep, "healthy_verify": True})

    ctx.mount(faulty_plugin, PluginMeta(name="faulty", kind="tool_hook", purpose="test isolation"))
    ctx.mount(healthy_plugin, PluginMeta(name="healthy", kind="tool_hook", purpose="test sibling"))

    assert ctx.collect_prompt_sections({}) == ["healthy prompt"]

    args, hints, block = ctx.run_before_tool("write_xml", {"xml": "<mujoco/>"}, {})
    assert block is None
    assert args == {"xml": "<mujoco/>"}
    assert any("[faulty] hook error: RuntimeError: before boom" in h for h in hints)
    assert "[healthy] healthy before" in hints

    after_res = ctx.run_after_tool("write_xml", {}, {"ok": True}, {})
    assert after_res == {"ok": True, "healthy_after": True}

    ver_res = ctx.run_after_verify("<mujoco/>", {"compiled": True})
    assert ver_res == {"compiled": True, "healthy_verify": True}

    assert ctx.unmount("faulty") is True
    assert ctx.mounted_names() == ["healthy"]
