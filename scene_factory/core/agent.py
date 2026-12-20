"""Native multimodal Scene-to-MJCF Agent loop.

Assumes the LLM is capable: no welded workflow state machines, no category
whitelists, and no hardcoded bad-case interceptions. All optional guidance or
guardrails live outside this loop as reversible Cordis plugins. Every run
produces a post-training-ready multimodal trace.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

from ..cordis.kernel import CordisContext
from .assets import AssetCatalog
from .llm import ChatModel, image_to_data_url
from .mjcf import write_xml_atomic
from .photo import photo_base, photo_package, reference_size
from .randomizer import RandomizedVariant, randomize_xml
from .tools import NAKED_EDIT_TOOLS, SceneToolbox, SceneWorkspace
from .trace import AgentTrace, describe_image_file
from .verifier import VerificationReport, verify_mujoco_xml


_BASE_SYSTEM_PROMPT = """\
You are SceneFactory, an autonomous 3D physical scene authoring agent whose goal is to produce \
a clean, high-fidelity, physically stable MuJoCo MJCF XML scene matching the user's text and \
optional reference image(s).

You have full agency over how to construct and refine the scene:
- Use `search_assets` and `insert_asset` (including batch `items: [...]` and `shape:...` primitives for uncataloged objects) when building object layouts, and `edit_object`, `configure_camera`, `settle_scene`, or `inspect_image_crop` as needed.
- Use `write_xml` or `edit_xml` freely for custom geometry, materials, and lighting.
- Keep movable objects dynamic (`<freejoint/>`); do not freeze movable objects into static bodies to pass verification.
- Call `verify_xml` to check compilation, settling stability, and rendered views, diagnosing and fixing any errors, penetrations, falls, or visual mismatches yourself.
- When you are satisfied with the verified XML, reply concisely summarizing the final scene."""

_NAKED_SYSTEM_PROMPT = """\
You are an autonomous 3D scene authoring agent. Produce a complete, valid MuJoCo MJCF XML \
(`<mujoco>...</mujoco>`) matching the user's description and optional reference image(s), \
including a floor plane, static support furniture, and movable objects (`<freejoint/>`) as appropriate.

You only have basic file-editing tools (`write_xml` and `edit_xml`) and no external simulator or \
verification tool. Write the complete XML via `write_xml` (and optionally refine it via `edit_xml`), \
then reply concisely when finished."""

_INLINE_MUJOCO_RE = re.compile(r"(<mujoco\b[\s\S]*?</mujoco>)", re.IGNORECASE)


@dataclass
class AgentResult:
    xml: str
    xml_sha256: str
    verification: VerificationReport
    trace: AgentTrace
    variants: list[RandomizedVariant] = field(default_factory=list)
    final_message: str = ""
    output_dir: Path | None = None
    wrote_xml: bool = False


class SceneAgent:
    """Thin, transparent multi-turn VLM/LLM loop over MuJoCo XML tools."""

    MODES = ("full", "naked")

    def __init__(
        self,
        model: ChatModel,
        *,
        catalog: AssetCatalog | None = None,
        cordis: CordisContext | None = None,
        max_turns: int = 12,
        mode: str = "full",
        allowed_tools: Sequence[str] | None = None,
    ) -> None:
        if max_turns < 1:
            raise ValueError("max_turns must be >= 1")
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}, got {mode!r}")
        self.model = model
        self.catalog = catalog or AssetCatalog()
        self.cordis = cordis or CordisContext()
        self.max_turns = int(max_turns)
        self.mode = mode
        self.allowed_tools = (
            tuple(allowed_tools)
            if allowed_tools is not None
            else (NAKED_EDIT_TOOLS if mode == "naked" else None)
        )

    def run(
        self,
        prompt: str,
        *,
        images: Sequence[str | Path] = (),
        output_dir: str | Path | None = None,
        randomize_count: int = 0,
        seed: int = 42,
        verify_final: bool = True,
        allow_static: bool = False,
        required_dynamic: Sequence[str] = (),
    ) -> AgentResult:
        out_dir = Path(output_dir).resolve() if output_dir else None
        if out_dir:
            out_dir.mkdir(parents=True, exist_ok=True)

        workspace = SceneWorkspace(
            allow_static=allow_static,
            required_dynamic=tuple(required_dynamic),
            render_root=(out_dir / "renders") if out_dir else None,
            reference_images=tuple(Path(p) for p in images),
        )
        if images:
            workspace.xml = photo_base()
        toolbox = SceneToolbox(
            catalog=self.catalog,
            workspace=workspace,
            allowed_tools=self.allowed_tools,
        )
        exposed_tool_names = [s["function"]["name"] for s in toolbox.schemas]

        state: dict[str, Any] = {
            "prompt": prompt,
            "has_images": bool(images),
            "mode": self.mode,
            "turn": 0,
            "xml": workspace.xml,
        }
        base_prompt = _NAKED_SYSTEM_PROMPT if self.mode == "naked" else _BASE_SYSTEM_PROMPT
        prompt_parts = [base_prompt, *self.cordis.collect_prompt_sections(state)]
        system_prompt = "\n\n".join(prompt_parts)

        # Build live multimodal user message AND lightweight trace-safe record.
        live_user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        trace_user_content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        input_image_meta: list[dict[str, Any]] = []
        for img_path in images:
            data_url, mime = image_to_data_url(img_path)
            meta = describe_image_file(img_path, mime)
            input_image_meta.append(meta)
            live_user_content.append({"type": "image_url", "image_url": {"url": data_url}})
            trace_user_content.append({"type": "image_ref", **meta})

        live_messages: list[dict[str, Any]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": live_user_content if images else prompt},
        ]
        trace = AgentTrace(
            prompt=prompt,
            model=self.model.model,
            agent_mode=self.mode,
            exposed_tools=exposed_tool_names,
            input_images=input_image_meta,
            cordis_plugins=self.cordis.snapshot(),
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": trace_user_content if images else prompt},
            ],
        )

        final_message = ""
        for turn in range(1, self.max_turns + 1):
            state["turn"] = turn
            trace.turns = turn
            response = self.model.chat(live_messages, tools=toolbox.schemas)
            if response.model:
                trace.model = response.model
            trace.add_usage(response.usage)

            live_asst: dict[str, Any] = {"role": "assistant", "content": response.content}
            trace_asst: dict[str, Any] = {"role": "assistant", "content": response.content}
            if response.reasoning:
                # Reasoning models (e.g. DeepSeek) require `reasoning_content` echoed in follow-up turns.
                live_asst["reasoning_content"] = response.reasoning
                trace_asst["reasoning"] = response.reasoning
            if response.tool_calls:
                serialized_calls = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": json.dumps(tc.arguments, ensure_ascii=False),
                        },
                    }
                    for tc in response.tool_calls
                ]
                live_asst["tool_calls"] = serialized_calls
                trace_asst["tool_calls"] = serialized_calls
            live_messages.append(live_asst)
            trace.messages.append(trace_asst)

            if not response.tool_calls:
                final_message = response.content
                break

            rendered_for_turn: list[dict[str, Any]] = []
            for tc in response.tool_calls:
                state["xml"] = workspace.xml
                args, hints, block_reason = self.cordis.run_before_tool(tc.name, tc.arguments, state)
                if block_reason is not None:
                    result: dict[str, Any] = {"ok": False, "blocked": True, "error": block_reason}
                    imgs: list[dict[str, Any]] = []
                else:
                    result, imgs = toolbox.execute(tc.name, args)
                    state["xml"] = workspace.xml
                    if hints:
                        result["advisory_hints"] = hints
                    if tc.name == "verify_xml" and "verification" in result:
                        result["verification"] = self.cordis.run_after_verify(
                            workspace.xml, result["verification"]
                        )
                    result = self.cordis.run_after_tool(tc.name, args, result, state)

                serialized = json.dumps(result, ensure_ascii=False)
                tool_msg = {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": serialized}
                live_messages.append(tool_msg)
                trace.messages.append(tool_msg)
                rendered_for_turn.extend(imgs)

            # Feed rendered MuJoCo views back to the VLM for genuine visual self-correction.
            # Compact superseded verify_xml base64 renders in `live_messages` so multi-turn
            # HTTP payloads stay small while `trace.messages` retains all `image_ref` pointers.
            if rendered_for_turn:
                has_verify_render = any(img.get("kind") != "reference_crop" for img in rendered_for_turn)
                if has_verify_render:
                    for prev_msg in live_messages:
                        prev_content = prev_msg.get("content")
                        if (
                            prev_msg.get("role") == "user"
                            and isinstance(prev_content, list)
                            and prev_content
                            and isinstance(prev_content[0], dict)
                            and str(prev_content[0].get("text", "")).startswith("Rendered MuJoCo views from verify_xml")
                        ):
                            prev_msg["content"] = [
                                p for p in prev_content if isinstance(p, dict) and p.get("type") == "text"
                            ]
                header_txt = (
                    f"Rendered MuJoCo views from verify_xml (turn {turn}):"
                    if has_verify_render
                    else f"Zoomed reference image crop(s) with UV grid (turn {turn}):"
                )
                live_obs: list[dict[str, Any]] = [{"type": "text", "text": header_txt}]
                trace_obs: list[dict[str, Any]] = [{"type": "text", "text": header_txt}]
                for img in rendered_for_turn:
                    live_obs.append(
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{img['png_base64']}"},
                        }
                    )
                    trace_obs.append(
                        {
                            "type": "image_ref",
                            "camera": img["camera"],
                            "path": img.get("path"),
                            "sha256": img["sha256"],
                            "mime_type": "image/png",
                        }
                    )
                live_messages.append({"role": "user", "content": live_obs})
                trace.messages.append({"role": "user", "content": trace_obs})

        wrote_xml = workspace.modified
        if not wrote_xml and final_message:
            match = _INLINE_MUJOCO_RE.search(final_message)
            if match:
                workspace.xml = match.group(1)
                wrote_xml = True

        xml = workspace.xml if wrote_xml else ""
        xml_sha = hashlib.sha256(xml.encode("utf-8")).hexdigest()
        verification = workspace.last_verification
        if not wrote_xml:
            verification = VerificationReport(
                compiled=False,
                xml_sha256=xml_sha,
                error="Agent finished without writing any MuJoCo XML",
            )
        elif verify_final and (
            verification is None or verification.xml_sha256 != xml_sha
            or verification.settle_steps < 150 or (images and not verification.renders)
        ):
            verification = verify_mujoco_xml(
                xml,
                **workspace.physics_contract(),
                render=True,
                render_dir=(out_dir / "renders" / "final") if out_dir else None,
                **reference_size(workspace.reference_images),
            )
        if verification is None or verification.xml_sha256 != xml_sha:
            verification = VerificationReport(compiled=False, xml_sha256=xml_sha)

        variants = list(workspace.variants)
        if randomize_count > 0 and not variants and verification.compiled:
            variants, _ = randomize_xml(xml, count=randomize_count, seed=seed)

        trace.final_xml_sha256 = xml_sha
        trace.verification = verification.to_dict(include_base64=False)
        trace.verifier_score = verification.score
        trace.variant_count = len(variants)
        trace.fragment_cache = toolbox.fragments.stats()

        if out_dir:
            if xml:
                xml_path = write_xml_atomic(out_dir / "scene.xml", xml)
                trace.final_xml_path = str(xml_path.resolve())
            if variants:
                vdir = out_dir / "variants"
                vdir.mkdir(parents=True, exist_ok=True)
                for var in variants:
                    write_xml_atomic(vdir / f"variant_{var.index:03d}_seed{var.seed}.xml", var.xml)
            trace.save(out_dir / "trace.json")
            if images and xml and verify_final:
                workspace.xml = xml
                photo_package(workspace, verification, out_dir)

        return AgentResult(
            xml=xml,
            xml_sha256=xml_sha,
            verification=verification,
            trace=trace,
            variants=variants,
            final_message=final_message,
            output_dir=out_dir,
            wrote_xml=wrote_xml,
        )
