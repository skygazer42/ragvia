"""Build self-contained, data-free ontology Skill packages."""

import json
from collections import defaultdict
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path
from typing import Literal
from uuid import UUID
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

from app.models.knowledge_graph.enterprise_ontology import EnterpriseOntology, EnterpriseOntologyVersion
from app.rag.kg.enterprise_ontology.definition import ObjectBinding, ObjectDefinition, OntologyDefinition
from app.rag.kg.enterprise_ontology.proposal import OntologyProposal

_GENERATION_SKILL = Path(__file__).with_name("builtin_skills") / "ontology_generation" / "SKILL.md"
_RUNTIME_ROOT = "/api/v1/kg/ontologies"


@dataclass(frozen=True, slots=True)
class SkillFile:
    path: str
    content: str


@dataclass(frozen=True, slots=True)
class SkillSummary:
    file_count: int
    object_count: int = 0
    relation_count: int = 0
    metric_count: int = 0
    rule_count: int = 0
    function_count: int = 0


@dataclass(frozen=True, slots=True)
class OntologySkillPackage:
    skill_name: str
    kind: Literal["question", "generation"]
    title: str
    summary: SkillSummary
    files: tuple[SkillFile, ...]
    ontology_id: UUID | None = None
    ontology: str | None = None
    version_id: UUID | None = None
    version_number: int | None = None
    data_included: Literal[False] = False

    @property
    def filename(self) -> str:
        if self.kind == "generation":
            return "ontology-generation-skill.zip"
        return f"{self.ontology}-v{self.version_number}-question-skill.zip"


@cache
def generation_skill_system_prompt() -> str:
    return _GENERATION_SKILL.read_text(encoding="utf-8")


@cache
def build_generation_skill_package() -> OntologySkillPackage:
    files = {
        "SKILL.md": generation_skill_system_prompt(),
        "schema/ontology_proposal.schema.json": _json(OntologyProposal.model_json_schema(by_alias=True)),
    }
    return OntologySkillPackage(
        skill_name="ontology-generation",
        kind="generation",
        title="生成本体 Skill",
        summary=SkillSummary(file_count=len(files) + 1),
        files=_with_manifest(files, "ontology-generation", "generation"),
    )


def build_question_skill_package(
    workspace: EnterpriseOntology, version: EnterpriseOntologyVersion
) -> OntologySkillPackage:
    definition = OntologyDefinition.model_validate(version.definition)
    base = f"{_RUNTIME_ROOT}/{workspace.id}/versions/{version.id}"
    files = {
        "SKILL.md": _question_instructions(definition, workspace, version, base),
        **_reference_files(definition),
    }
    files["references/index.md"] = _reference_index(definition, version.number, files)
    metadata = {
        "ontology_id": workspace.id,
        "ontology": definition.ontology,
        "version_id": version.id,
        "version_number": version.number,
    }
    return OntologySkillPackage(
        skill_name="ontology-question",
        kind="question",
        title="问数 Skill",
        summary=SkillSummary(
            file_count=len(files) + 1,
            object_count=len(definition.object_types),
            relation_count=len(definition.relations),
            metric_count=len(definition.metrics),
            rule_count=len(definition.rules),
            function_count=len(definition.functions),
        ),
        files=_with_manifest(files, "ontology-question", "question", **metadata),
        **metadata,
    )


def render_skill_zip(package: OntologySkillPackage) -> bytes:
    buffer = BytesIO()
    with ZipFile(buffer, "w") as archive:
        for file in package.files:
            entry = ZipInfo(file.path, date_time=(1980, 1, 1, 0, 0, 0))
            entry.create_system = 3
            archive.writestr(entry, file.content.encode("utf-8"), compress_type=ZIP_DEFLATED)
    return buffer.getvalue()


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n"


def _with_manifest(files: dict[str, str], skill_name: str, kind: str, **metadata: object) -> tuple[SkillFile, ...]:
    manifest = {
        "skill_name": skill_name,
        "kind": kind,
        "data_included": False,
        "files": sorted([*files, "manifest.json"]),
        **{key: str(value) if isinstance(value, UUID) else value for key, value in metadata.items()},
    }
    return tuple(
        SkillFile(path, content) for path, content in sorted({**files, "manifest.json": _json(manifest)}.items())
    )


def _question_instructions(
    definition: OntologyDefinition, workspace: EnterpriseOntology, version: EnterpriseOntologyVersion, base: str
) -> str:
    guidance = []
    if definition.named_queries:
        guidance.append(
            "- `references/queries.md`：具名业务查询的口径、逻辑对象和参数。向 `/ask` 表达查询需求与筛选值，由平台执行保存的查询。"
        )
    if definition.concepts:
        guidance.append(
            "- `references/concepts.md`：知识概念的名称、别名和说明。使用 `/ask/knowledge` 时指定知识库范围，按返回引文取证。"
        )
    if definition.document_metadata:
        guidance.append(
            "- `references/document-metadata.md`：文档属性的类型、必填要求和提取方式，用于核对文档证据口径。"
        )
    references = "\n".join(guidance)
    return f"""---
name: ontology-question
description: 按固定的 MimirQ 企业本体运行版本问数和查询业务语义。
---

# 问数 Skill

- 本体标识 `{definition.ontology}`，ontology_id `{workspace.id}`
- 运行版本：版本 {version.number}，version_id `{version.id}`

先阅读 `references/index.md`，再按问题读取相关对象、关系、指标、规则或函数的资料。使用其中定义的语义标识、业务主键、指标单位与筛选口径。

{references}

## 运行接口

- 使用 `POST {base}/ask` 提交 `question`，可带 `history`、`dataset_ids`、`document_ids` 和 `observed_at`。保留用户明确给出的业务条件与单位，切换版本或快照后重新开始对话。
- 用 `GET {base}/snapshots` 查看已保存的数据快照。可用带时区的 `at` 筛选截至该时刻的快照，结果按业务时间从新到旧排列。请核对实际业务时间和保存时间。
- 历史问数在 `/ask` 请求体传入 `snapshot_id`，或在指标接口使用同名查询参数。只使用当前运行版本返回的快照标识，缺失或失效时说明原因，不自动切换为实时数据。历史快照仅支持读取。
- `POST {base}/ask/knowledge`：提交 `question` 与至少一个 `dataset_ids`，可带 `document_ids` 和 `observed_at`。按返回的引用标注知识库证据。
- `POST {base}/objects/{{object_type}}/lookup`：传入 `key` 对象，按业务主键查找实例。
- `POST {base}/relations/{{relation_id}}/from/{{object_type}}`：传入起点对象的 `key`，查询已定义关系。
- 调用 `POST {base}/metrics/{{metric_id}}` 时只能使用指标允许的筛选字段。用 `filters` 表达等值筛选，用 `conditions` 传入包含 `field`、`operator`、`values` 的条件。所有条件同时生效，单字段多选用 `in`，排除用 `not_in`。区间可用 `ge` 和 `lt` 组合。按需传入 `group_by`、`start`、`end`。
- `POST {base}/rules/{{rule_id}}`：传入目标对象的 `key`，可带 `observed_at`，读取规则判定和证据。
- `POST {base}/functions/{{function_id}}`：使用与所引用指标相同的查询参数读取计算结果。

以上接口用于当前版本的只读查询，实际执行权限由平台接口实时校验。以返回结果、冲突和不可用信息为准。

本包仅包含语义定义与查询口径（`data_included: false`），不包含实例数据、数据库连接串或来源凭据。
"""


def _reference_index(definition: OntologyDefinition, number: int, files: dict[str, str]) -> str:
    sections = (
        ("对象", definition.object_types, "objects/{id}.md"),
        ("关系", definition.relations, "relations/{id}.md"),
        ("指标", definition.metrics, "metrics.md"),
        ("规则", definition.rules, "rules.md"),
        ("函数", definition.functions, "functions.md"),
        ("具名查询", definition.named_queries, "queries.md"),
        ("知识概念", definition.concepts, "concepts.md"),
        ("文档属性", definition.document_metadata, "document-metadata.md"),
    )
    lines = [f"# `{definition.ontology}` · 版本 {number}", "", "## 文件", ""]
    lines.extend(f"- `{path}`" for path in sorted([*files, "manifest.json", "references/index.md"]))
    for title, entries, path in sections:
        lines.extend(["", f"## {title}（{len(entries)}）", ""])
        lines.extend(
            f"- [`{key}`]({path.format(id=key)}) · {_cell(entry.label or key)}"
            for key, entry in sorted(entries.items())
        )
    return "\n".join(lines).rstrip() + "\n"


def _reference_files(definition: OntologyDefinition) -> dict[str, str]:
    bindings: dict[str, list[ObjectBinding]] = defaultdict(list)
    for binding in definition.bindings:
        bindings[binding.object_type].append(binding)

    files = {
        f"references/objects/{key}.md": _object_reference(key, obj, bindings[key])
        for key, obj in definition.object_types.items()
    }
    for key, relation in definition.relations.items():
        files[f"references/relations/{key}.md"] = (
            f"# {_cell(relation.label or key)}\n\n"
            f"- 标识：`{key}`\n"
            f"- 起点：[`{relation.source_type}`](../objects/{relation.source_type}.md)\n"
            f"- 终点：[`{relation.target_type}`](../objects/{relation.target_type}.md)\n"
            f"- 基数：`{relation.cardinality}`\n"
        )
    for title, catalog, path, excluded in (
        ("指标", definition.metrics, "references/metrics.md", {"label"}),
        ("规则", definition.rules, "references/rules.md", {"label"}),
        ("具名查询", definition.named_queries, "references/queries.md", {"label", "sql", "sources"}),
        ("知识概念", definition.concepts, "references/concepts.md", {"label", "sources"}),
        ("文档属性", definition.document_metadata, "references/document-metadata.md", {"label"}),
    ):
        if catalog:
            files[path] = f"# {title}\n" + "".join(
                _detail(key, item.label or key, item.model_dump(mode="json", exclude=excluded, exclude_none=True))
                for key, item in sorted(catalog.items())
            )
    if definition.functions:
        files["references/functions.md"] = "# 函数\n" + "".join(
            f"\n## {_cell(function.label or key)}\n\n"
            f"- 标识：`{key}`\n"
            f"- 口径：按 [`{function.metric}`](metrics.md) 的对象、过滤和聚合口径计算，返回数值。\n"
            for key, function in sorted(definition.functions.items())
        )
    return files


def _detail(key: str, label: str, payload: dict[str, object]) -> str:
    return f"\n## {_cell(label)} · `{key}`\n\n```json\n{_json(payload)}```\n"


def _object_reference(key: str, obj: ObjectDefinition, bindings: list[ObjectBinding]) -> str:
    business_key = " → ".join(f"`{field}`" for field in obj.key)
    lines = [
        f"# {_cell(obj.label or key)}",
        "",
        f"- 标识：`{key}`",
        f"- 业务主键（有序）：{business_key}",
        "",
        "| 标识 | 显示名 | 类型 | 必填 | 枚举值 |",
        "| --- | --- | --- | --- | --- |",
    ]
    for field, prop in sorted(obj.properties.items()):
        values = "、".join(_cell(value) for value in prop.enum) or "—"
        prop_type = f"{prop.type}（多值）" if prop.multiple else prop.type
        required = "是" if prop.required or field in obj.key else "否"
        lines.append(f"| `{field}` | {_cell(prop.label or field)} | {prop_type} | {required} | {values} |")
    lines.extend(["", "## 绑定来源", ""])
    lines.extend(sorted(_binding_summary(binding) for binding in bindings) or ["暂无绑定来源。"])
    return "\n".join(lines) + "\n"


def _binding_summary(binding: ObjectBinding) -> str:
    if binding.edo_binding is not None:
        edo = binding.edo_binding
        source = f"EDO 表 {_cell(edo.table)}（EDO 版本 {edo.working_revision}）"
    elif binding.role == "document_evidence":
        source = "文档证据"
    elif binding.asset_id.startswith("catalog:"):
        source = "MySQL 目录表"
    else:
        source = "表格快照"
    return f"- `{binding.role}` · {source}"


def _cell(value: str) -> str:
    return " ".join(value.splitlines()).replace("|", "\\|")
