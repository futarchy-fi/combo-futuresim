"""Dated model evidence for historical question writers. Run python -m src.models [YYYY-MM-DD]."""
from datetime import date
from typing import NamedTuple


class Model(NamedTuple):
    name: str
    cutoff: str | None  # Preserve the publisher's precision.
    basis: str
    snapshot: str | None  # A fixed version that already existed on this date.
    source: str
    note: str = ""

    def predates(self, day: str) -> bool:
        # Even post-training must predate the replay. Historical corpus dates alone
        # cannot establish that. Hosted aliases without a fixed version stay out.
        day = date.fromisoformat(day).isoformat()
        if self.snapshot is None or self.snapshot >= day:
            return False
        return self.cutoff is None or day[:len(self.cutoff)] > self.cutoff


OAI = "https://developers.openai.com/api/docs/models/"
CLAUDE = "https://platform.claude.com/docs/en/about-claude/models/overview"
GEMINI = "https://ai.google.dev/gemini-api/docs/models/"
HF = "https://huggingface.co/"
TALKIE = "https://talkie-lm.com/"

# A date under snapshot is an upper bound on exposure for those exact weights.
# For newer reconstructions of historical corpora, report the intended period
# separately. No implication of current endpoint availability or model quality.
MODELS = (
    Model("TimeCapsuleLLM London v2 1.2B", "1875", "corpus", None,
          HF + "haykgrigorian/TimeCapsuleLLM-London-1800-1875-v2-1.2B", "London texts from 1800 to 1875."),
    Model("TypewriterLM 7.24B", "1913", "target", None, "https://arxiv.org/abs/2606.02991",
          "The authors evaluated recall of later events. Treat as an experimental reconstruction."),
    Model("talkie-1930-13b-base", "1930-12-31", "target", None, TALKIE,
          "The authors report knowledge of WWII and the United Nations in the 13B model."),
    Model("talkie-1930-13b-it", "1930-12-31", "target", None, TALKIE,
          "Also used Claude Sonnet 4.6 feedback and synthetic chats with Opus 4.6."),
    Model("GPT-2 XL original 1.5B", None, "release", "2019-11-05", "https://openai.com/index/gpt-2-1-5b-release/"),
    Model("GPT-J 6B original", None, "released by", "2021-06-16",
          "https://github.com/kingoflolz/mesh-transformer-jax/issues/17"),
    Model("Llama 2 70B Chat", "2023-07", "tuning", "2023-07-31",
          "https://github.com/meta-llama/llama/blob/main/MODEL_CARD.md", "Pretraining ended in September 2022. Tuning extended into July 2023."),
    Model("Mistral-7B-Instruct-v0.1", None, "release", "2023-09-27", "https://mistral.ai/news/announcing-mistral-7b/"),
    Model("Llama 3.1 70B Instruct", "2023-12", "pretraining", "2024-07-23",
          "https://github.com/meta-llama/llama-models/blob/main/models/llama3_1/MODEL_CARD.md"),
    Model("gpt-4o-2024-11-20", "2023-10-01", "knowledge", "2024-11-20", OAI + "gpt-4o"),
    Model("gpt-4.1-2025-04-14", "2024-06-01", "knowledge", "2025-04-14", OAI + "gpt-4.1"),
    Model("gpt-4.1-mini-2025-04-14", "2024-06-01", "knowledge", "2025-04-14", OAI + "gpt-4.1-mini"),
    Model("claude-sonnet-4-20250514", "2025-03", "training", "2025-05-14",
          "https://docs.anthropic.com/en/docs/about-claude/models/overview", "Provider table archived September 28, 2025."),
    Model("gemini-2.0-flash", "2024-08", "knowledge", None, GEMINI + "gemini-2.0-flash", "Unpinned endpoint."),
    Model("gemini-2.5-pro", "2025-01", "knowledge", None, GEMINI + "gemini-2.5-pro", "Unpinned endpoint."),
    Model("gemini-2.5-flash", "2025-01", "knowledge", None, GEMINI + "gemini-2.5-flash", "Unpinned endpoint."),
    Model("gpt-oss-20b", "2024-06-01", "knowledge", "2025-08-26", OAI + "gpt-oss-20b",
          HF + "openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee"),
    Model("gpt-oss-120b", "2024-06-01", "knowledge", "2025-08-26", OAI + "gpt-oss-120b",
          HF + "openai/gpt-oss-120b/tree/b5c939de8f754692c1647ca79fbf85e8c1e70f8a"),
    Model("gpt-5-2025-08-07", "2024-09-30", "knowledge", "2025-08-07", OAI + "gpt-5"),
    Model("claude-sonnet-4-5-20250929", "2025-07", "training", "2025-09-29", CLAUDE, "Provider table archived December 31, 2025."),
    Model("claude-haiku-4-5-20251001", "2025-07", "training", "2025-10-01", CLAUDE, "Provider table archived December 31, 2025."),
    Model("claude-opus-4-5-20251101", "2025-08", "training", "2025-11-01", CLAUDE, "Provider table archived December 31, 2025."),
    Model("gpt-5.2-2025-12-11", "2025-08-31", "knowledge", "2025-12-11", OAI + "gpt-5.2"),
    Model("claude-opus-4-6", "2025-08", "training", "2026-02-05", CLAUDE, "https://www.anthropic.com/news/claude-opus-4-6"),
    Model("claude-sonnet-4-6", "2026-01", "training", "2026-02-17", CLAUDE, "https://www.anthropic.com/news/claude-sonnet-4-6"),
    Model("gpt-5.4-2026-03-05", "2025-08-31", "knowledge", "2026-03-05", OAI + "gpt-5.4"),
    Model("gpt-5.5-2026-04-23", "2025-12-01", "knowledge", "2026-04-23", OAI + "gpt-5.5"),
    Model("gpt-6-astra", "2026-04-30", "knowledge", None, OAI + "gpt-6-astra"),
    Model("gpt-6.3-astra", "2026-05-18", "knowledge", None, OAI + "gpt-6.3-astra"),
    Model("claude-opus-5-5", "2026-06", "training", None, "https://platform.claude.com/docs/en/models/opus-5-5/overview"),
    Model("gemini-4-argon", None, "unknown", None, GEMINI + "gemini-4-argon", "A latest update date does not establish training coverage."),
)

BY_NAME = {m.name: m for m in MODELS}

if __name__ == "__main__":
    import sys
    day = date.fromisoformat(sys.argv[1]).isoformat() if len(sys.argv) > 1 else None
    print("model\tcutoff\tbasis\tsnapshot\tpredates_day\tsource\tnote")
    for m in MODELS:
        print(m.name, m.cutoff or "-", m.basis, m.snapshot or "-",
              m.predates(day) if day else "-", m.source, m.note, sep="\t")
