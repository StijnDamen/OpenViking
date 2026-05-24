# Copyright (c) 2026 Beijing Volcano Engine Technology Co., Ltd.
# SPDX-License-Identifier: AGPL-3.0
"""Pure unit tests for the 'name' -> 'skill_name' LLM-compat normalisation.

These tests exercise schema_model_generator._SkillsItemNormalizer without
importing any server / RAGFS / LLM machinery, so they run in any environment.
"""

import pytest

from openviking.session.memory.dataclass import MemoryField, MemoryTypeSchema
from openviking.session.memory.merge_op.base import FieldType, MergeOp
from openviking.session.memory.schema_model_generator import SchemaModelGenerator


# ---------------------------------------------------------------------------
# Shared fixtures
# ---------------------------------------------------------------------------


@pytest.fixture
def skills_schema():
    return MemoryTypeSchema(
        memory_type="skills",
        description="Skills memory",
        fields=[
            MemoryField(
                name="skill_name",
                field_type=FieldType.STRING,
                description="Skill name",
                merge_op=MergeOp.IMMUTABLE,
            ),
            MemoryField(
                name="guidelines",
                field_type=FieldType.STRING,
                description="Guidelines",
                merge_op=MergeOp.PATCH,
            ),
        ],
        filename_template="{{ skill_name }}.md",
        directory="test://skills",
    )


@pytest.fixture
def profile_schema():
    return MemoryTypeSchema(
        memory_type="profile",
        description="Profile memory",
        fields=[
            MemoryField(
                name="content",
                field_type=FieldType.STRING,
                description="Content",
                merge_op=MergeOp.PATCH,
            ),
        ],
        filename_template="profile.md",
        directory="test://profile",
    )


# ---------------------------------------------------------------------------
# Flat-model level
# ---------------------------------------------------------------------------


class TestSkillNameNormalizationFlatModel:
    def test_name_aliased_to_skill_name(self, skills_schema):
        generator = SchemaModelGenerator([skills_schema])
        SkillsData = generator.create_flat_data_model(skills_schema)

        item = SkillsData.model_validate(
            {"page_id": 1, "name": "Alias Test", "guidelines": "some content"}
        )
        assert item.skill_name == "Alias Test"

    def test_skill_name_not_overwritten_when_both_present(self, skills_schema):
        generator = SchemaModelGenerator([skills_schema])
        SkillsData = generator.create_flat_data_model(skills_schema)

        item = SkillsData.model_validate(
            {"page_id": 1, "skill_name": "Direct", "name": "ShouldBeIgnored", "guidelines": "x"}
        )
        assert item.skill_name == "Direct"

    def test_skill_name_direct_still_works(self, skills_schema):
        generator = SchemaModelGenerator([skills_schema])
        SkillsData = generator.create_flat_data_model(skills_schema)

        item = SkillsData.model_validate({"page_id": 1, "skill_name": "MySkill"})
        assert item.skill_name == "MySkill"

    def test_non_skills_type_name_field_not_rewritten(self, profile_schema):
        """profile and other types must not gain skill_name from a 'name' key."""
        generator = SchemaModelGenerator([profile_schema])
        ProfileData = generator.create_flat_data_model(profile_schema)

        # 'name' is an extra field — extra="ignore" drops it silently; no skill_name injected
        item = ProfileData.model_validate({"page_id": 1, "name": "Alice", "content": "hello"})
        assert not hasattr(item, "skill_name")
        assert item.content == "hello"


# ---------------------------------------------------------------------------
# StructuredMemoryOperations level (end-to-end within pure Python)
# ---------------------------------------------------------------------------


class TestSkillNameNormalizationStructuredOps:
    def test_skills_list_with_name_alias(self, skills_schema, profile_schema):
        """The production failure scenario: skills items use 'name' instead of 'skill_name'."""
        generator = SchemaModelGenerator([skills_schema, profile_schema])
        ops_model = generator.create_structured_operations_model(role_scope=None)

        ops = ops_model.model_validate(
            {"skills": [{"page_id": 1, "name": "Dauwpop Handling", "guidelines": "handle it"}]}
        )
        assert len(ops.skills) == 1
        assert ops.skills[0].skill_name == "Dauwpop Handling"

    def test_profile_name_not_rewritten_in_structured_ops(self, skills_schema, profile_schema):
        """profile items in structured ops must not have skill_name injected."""
        generator = SchemaModelGenerator([skills_schema, profile_schema])
        ops_model = generator.create_structured_operations_model(role_scope=None)

        ops = ops_model.model_validate(
            {"profile": [{"page_id": 2, "name": "Alice", "content": "bio"}]}
        )
        assert len(ops.profile) == 1
        assert not hasattr(ops.profile[0], "skill_name")
