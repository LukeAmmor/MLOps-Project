"""The parameter editor, generated from an option's catalog schema (the JSON schema the step's
pause carries): one widget per parameter, chosen by its type. Lists of plan items (the
cleaning plan) are edited as JSON, with the plan shown in words above. What the person enters
is checked locally against the catalog (pipeline/catalog), then again, with the data, by the
step's container when the decision arrives."""
import json

import streamlit as st

from approval_ui import view

NONE = "(none)"


def _types(prop: dict) -> tuple[dict, bool]:
    """(the non-null schema, whether null is allowed)."""
    variants = prop.get("anyOf")
    if not variants:
        return prop, False
    real = [v for v in variants if v.get("type") != "null"]
    return (real[0] if real else {}), len(real) < len(variants)


def _label(name: str, prop: dict, required: bool) -> str:
    return name + ("" if required else " (optional)")


def field(name: str, prop: dict, value, required: bool, key: str, columns: list[str]):
    """(value, error or None) for one parameter."""
    schema, nullable = _types(prop)
    kind, help_text = schema.get("type"), prop.get("description")
    label = _label(name, prop, required)
    is_column = "column" in (help_text or "") and columns
    if kind == "string" and (schema.get("enum") or (is_column and name != "fill_value")):
        choices = list(schema.get("enum") or columns)
        if nullable or not required:
            choices = [NONE] + choices
        current = NONE if value is None else value
        index = choices.index(current) if current in choices else 0
        picked = st.selectbox(label, choices, index=index, key=key, help=help_text)
        return (None if picked == NONE else picked), None
    if kind == "string":
        text = st.text_input(label, value="" if value is None else str(value), key=key, help=help_text)
        return (text if text or required else None), None
    if kind == "boolean":
        return st.checkbox(label, value=bool(value), key=key, help=help_text), None
    if kind in ("integer", "number"):
        integer = kind == "integer"
        cast = int if integer else float
        low, high = schema.get("minimum"), schema.get("maximum")
        number = st.number_input(label, min_value=cast(low) if low is not None else None,
                                 max_value=cast(high) if high is not None else None,
                                 value=cast(value) if value is not None else None, step=1 if integer else 0.05,
                                 format=None if integer else "%.2f", key=key, help=help_text,
                                 placeholder="none" if nullable else None)
        return (cast(number) if number is not None else None), None
    if kind == "array" and schema.get("items", {}).get("type") == "string":
        choices = list(schema["items"].get("enum") or columns)
        current = [v for v in (value or [])]
        if choices:
            return st.multiselect(label, choices + [v for v in current if v not in choices], default=current, key=key,
                                  help=help_text), None
        text = st.text_input(label + " — comma separated", value=", ".join(current), key=key, help=help_text)
        return [v.strip() for v in text.split(",") if v.strip()], None
    additional = schema.get("additionalProperties")
    if kind == "object" and isinstance(additional, dict) and additional.get("enum") and columns:
        current = dict(value or {})
        picked = st.multiselect(label, columns + [c for c in current if c not in columns], default=list(current),
                                key=key, help=help_text)
        mapping, grid = {}, st.columns(3) if picked else []
        for i, column in enumerate(picked):
            options = list(additional["enum"])
            default = current.get(column, options[0])
            mapping[column] = grid[i % 3].selectbox(f"{column} becomes", options,
                                                    index=options.index(default) if default in options else 0,
                                                    key=f"{key}-{column}")
        return mapping, None
    text = st.text_area(label + " (JSON)", value=json.dumps(value if value is not None else
                                                             ([] if kind == "array" else {}), indent=2),
                        key=key, help=help_text, height=220)
    try:
        return json.loads(text), None
    except json.JSONDecodeError as e:
        return value, f"{name}: not valid JSON ({e.msg}, line {e.lineno})"


def editor(option: str, schema: dict, initial: dict | None, key: str, columns: list[str]) -> tuple[dict, list[str]]:
    """Every parameter of the option; returns (params, errors). Parameters left at none are
    omitted, so the catalog's defaults apply."""
    initial = dict(initial or {})
    params, errors = {}, []
    properties = schema.get("properties") or {}
    if not properties:
        st.caption("This option has no parameters.")
        return {}, []
    required = set(schema.get("required") or [])
    for name, prop in properties.items():
        value = initial.get(name, prop.get("default"))
        result, error = field(name, prop, value, name in required, f"{key}-{name}", columns)
        if error:
            errors.append(error)
        if result is not None and result != [] and result != {} or name in required:
            params[name] = result
    if option == "cleaning_plan" and not errors:
        st.markdown("**The plan in words**")
        st.markdown("\n".join(f"{i}. {line}" for i, line in enumerate(view.plan_lines(params), 1)))
    return params, errors


def local_check(option: str, params: dict) -> list[str]:
    """The catalog's check (types, ranges, choices), before anything is sent; for a cleaning
    plan, each item against its tool too. What needs the data (which columns exist, which kind
    they are) is checked by the step's container when the decision arrives."""
    from pipeline import catalog

    try:
        catalog.validate(option, params)
    except catalog.CatalogError as e:
        return [str(e)]
    errors = []
    if option == "cleaning_plan":
        for section in ("row_operations", "transforms"):
            for i, item in enumerate(params.get(section) or [], 1):
                try:
                    catalog.validate(item.get("tool"), item.get("params") or {})
                except catalog.CatalogError as e:
                    errors.append(f"{section} item {i}: {e}")
    return errors
