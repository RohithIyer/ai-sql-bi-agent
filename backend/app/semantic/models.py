from typing import Literal

from pydantic import BaseModel, Field


class SemanticMetric(BaseModel):
    description: str
    expression: str
    synonyms: list[str] = Field(default_factory=list)
    table: str | None = None
    format: Literal["currency", "percent", "number", "integer"] | None = None


class SemanticJoin(BaseModel):
    left_table: str
    left_column: str
    right_table: str
    right_column: str
    join_type: Literal["INNER", "LEFT", "RIGHT", "FULL"] = "INNER"
    description: str | None = None


class ColumnAnnotation(BaseModel):
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    sensitive: bool = False
    date_format: str | None = None


class TableAnnotation(BaseModel):
    description: str = ""
    columns: dict[str, ColumnAnnotation] = Field(default_factory=dict)


class SemanticModel(BaseModel):
    name: str
    description: str = ""
    version: str = "1.0"
    metrics: dict[str, SemanticMetric] = Field(default_factory=dict)
    tables: dict[str, TableAnnotation] = Field(default_factory=dict)
    joins: list[SemanticJoin] = Field(default_factory=list)
    business_rules: list[str] = Field(default_factory=list)
