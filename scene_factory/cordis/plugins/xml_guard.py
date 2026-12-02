"""Reversible technical safety plugin for MuJoCo XML tool calls.

Only guards against technical hazards (path traversal in XML file attributes,
non-finite NaN/Inf tokens) across both `write_xml` and `edit_xml`. Never enforces
semantic/category/layout whitelists.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any

from ...core.mjcf import patch_xml
from ..kernel import PluginScope


_NON_FINITE_RE = re.compile(r"\b(?:nan|inf|-inf|\+inf)\b", re.IGNORECASE)
_TRAVERSAL_RE = re.compile(r"(?:^|[\\/])\.\.(?:[\\/]|$)")
_FILE_ATTR_RE = re.compile(r"""\bfile\s*=\s*(?:"([^"]*)"|'([^']*)')""", re.IGNORECASE)


def _is_unsafe_file_attr(file_attr: str) -> bool:
    return bool(
        file_attr
        and (
            _TRAVERSAL_RE.search(file_attr)
            or file_attr.startswith(("/", "\\"))
            or (len(file_attr) >= 2 and file_attr[1] == ":")
        )
    )


def _find_unsafe_file_in_xml(xml_text: str) -> str | None:
    root = ET.fromstring(xml_text)
    for elem in root.iter():
        file_attr = elem.attrib.get("file", "")
        if _is_unsafe_file_attr(file_attr):
            return file_attr
    return None


def plugin(scope: PluginScope, config: dict[str, Any]) -> None:
    mode = str(config.get("mode", "advise")).lower()  # "advise" | "block"

    def _before_tool(
        tool_name: str, arguments: dict[str, Any], state: dict[str, Any]
    ) -> dict[str, Any] | None:
        if tool_name not in {"write_xml", "edit_xml"}:
            return None
        text = str(arguments.get("xml", arguments.get("new_text", "")))
        if _NON_FINITE_RE.search(text):
            msg = "XML contains non-finite numeric token (NaN/Inf); replace with finite numbers."
            return {"block": msg} if mode == "block" else {"hint": msg}

        for match in _FILE_ATTR_RE.finditer(text):
            candidate = match.group(1) or match.group(2) or ""
            if _is_unsafe_file_attr(candidate):
                return {
                    "block": (
                        f"External/absolute XML file path {candidate!r} is disallowed; "
                        "use inline mesh vertices or insert_asset."
                    )
                }

        candidate_xml: str | None = None
        if tool_name == "write_xml":
            candidate_xml = text
        elif tool_name == "edit_xml" and state.get("xml"):
            try:
                candidate_xml = patch_xml(
                    str(state["xml"]),
                    str(arguments.get("old_text", "")),
                    str(arguments.get("new_text", "")),
                )
            except ValueError:
                return None

        if candidate_xml is not None:
            try:
                unsafe_file = _find_unsafe_file_in_xml(candidate_xml)
            except ET.ParseError as exc:
                msg = f"XML syntax error before {tool_name}: {exc}"
                return {"block": msg} if mode == "block" else {"hint": msg}
            if unsafe_file is not None:
                return {
                    "block": (
                        f"External/absolute XML file path {unsafe_file!r} is disallowed; "
                        "use inline mesh vertices or insert_asset."
                    )
                }
        return None

    scope.on_before_tool(_before_tool)
