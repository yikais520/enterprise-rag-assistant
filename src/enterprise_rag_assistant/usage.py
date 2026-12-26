"""Agent generation only. Keep provider counts separate from estimated USD."""

from collections.abc import Sequence
from datetime import UTC, date, datetime

from pydantic import BaseModel, ConfigDict, Field, ValidationError


class TurnUsage(BaseModel):
    """Numeric fields from Gemini generateContent usageMetadata."""

    model_config = ConfigDict(frozen=True, strict=True, validate_by_name=True)

    prompt: int = Field(ge=0, validation_alias="promptTokenCount")
    cached: int = Field(default=0, ge=0, validation_alias="cachedContentTokenCount")
    tool_prompt: int = Field(
        default=0, ge=0, validation_alias="toolUsePromptTokenCount"
    )
    candidates: int = Field(default=0, ge=0, validation_alias="candidatesTokenCount")
    thinking: int = Field(default=0, ge=0, validation_alias="thoughtsTokenCount")

    @classmethod
    def from_gemini(cls, raw: object) -> TurnUsage | None:
        """Bad telemetry must never discard a valid answer or imply zero spend."""
        if not isinstance(raw, dict) or "promptTokenCount" not in raw:
            return None
        if "candidatesTokenCount" not in raw and "totalTokenCount" not in raw:
            return None
        try:
            counts = cls.model_validate(raw, by_alias=True, by_name=False)
        except ValidationError:
            return None
        total = counts.prompt + counts.tool_prompt + counts.candidates + counts.thinking
        if counts.cached > counts.prompt or raw.get("totalTokenCount", total) != total:
            return None
        return counts


type ModelCall = tuple[str, TurnUsage | None]


def _rates(model: str, day: date) -> tuple[int, int, int] | None:
    """Standard input, cached input, output in thousandths of USD per million."""
    # https://ai.google.dev/gemini-api/docs/pricing (checked 2026-12-25)
    if model == "gemini-3.5-flash-lite":
        return 300, 30, 2500
    if model == "gemini-3.6-flash":
        if day < date(2027, 1, 1):
            return 750, 75, 3750
        return 1500, 150, 7500
    return None


class QueryUsage(BaseModel):
    """One entry per generation turn. Missing telemetry invalidates the total."""

    model_config = ConfigDict(frozen=True)

    turns: tuple[TurnUsage | None, ...]
    turn_models: tuple[str, ...] = ()
    input_tokens: int | None = None
    cached_input_tokens: int | None = None
    output_tokens: int | None = None
    estimated_cost_usd: float | None = None
    estimated_cache_savings_usd: float | None = None

    @classmethod
    def summarize(cls, model: str, turns: Sequence[TurnUsage | None]) -> QueryUsage:
        return cls.from_calls([(model, turn) for turn in turns])

    @classmethod
    def from_calls(
        cls, calls: Sequence[ModelCall], *, day: date | None = None
    ) -> QueryUsage:
        day = day or datetime.now(UTC).date()
        paid = [(m, t) for m, t in calls if m != "offline-rule-agent-v1"]
        models = tuple(m for m, _ in paid)
        turns = tuple(t for _, t in paid)
        inputs = cached = outputs = cost = savings = 0
        priced = True
        for model, turn in paid:
            if turn is None:
                return cls(turns=turns, turn_models=models)
            n_in = turn.prompt + turn.tool_prompt
            n_out = turn.candidates + turn.thinking
            inputs += n_in
            cached += turn.cached
            outputs += n_out
            rates = _rates(model, day)
            if rates is None:
                priced = False
                continue
            input_rate, cached_rate, output_rate = rates
            discount = turn.cached * (input_rate - cached_rate)
            cost += n_in * input_rate + n_out * output_rate - discount
            savings += discount
        return cls(
            turns=turns,
            turn_models=models,
            input_tokens=inputs,
            cached_input_tokens=cached,
            output_tokens=outputs,
            estimated_cost_usd=cost / 1_000_000_000 if priced else None,
            estimated_cache_savings_usd=savings / 1_000_000_000 if priced else None,
        )

    def describe(self) -> str:
        cost = self.estimated_cost_usd
        price = "unknown" if cost is None else f"${cost:.8f}"
        if self.input_tokens is None:
            return "Agent tokens and cost unknown (incomplete provider usage)"
        savings = self.estimated_cache_savings_usd
        saved = "unknown" if savings is None else f"${savings:.8f}"
        return (
            f"Agent tokens | input {self.input_tokens}"
            f" ({self.cached_input_tokens} cached)"
            f" | output {self.output_tokens} | estimated cost {price}"
            f" | estimated cache savings {saved}"
        )
