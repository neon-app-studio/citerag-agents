import os

os.environ.setdefault("OTEL_INSTRUMENTATION_A2A_SDK_ENABLED", "false")
os.environ["LLM_PROVIDER"] = "stub"
os.environ.pop("CITERAG_AGENTS_ALLOW_PAID", None)
os.environ.pop("A2A_BEARER_TOKEN", None)
os.environ.pop("OPENAI_API_KEY", None)
