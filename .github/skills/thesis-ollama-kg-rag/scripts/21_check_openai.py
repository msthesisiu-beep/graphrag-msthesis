"""Smoke-test every OpenAI-backed model role in the active config (needs OPENAI_API_KEY)."""
import os
import sys

from common import llm, load_config

SCHEMA = {"type": "object", "properties": {"ok": {"type": "boolean"}}, "required": ["ok"]}


def main() -> int:
    if not os.environ.get("OPENAI_API_KEY"):
        print("OPENAI_API_KEY is not set")
        return 2
    cfg = load_config()
    roles = ["generator", "verifier", "evaluator", "kg_extractor"]
    models = [cfg["models"][r] for r in roles]
    if len(set(models)) != len(models):
        print("roles must use four different models:", models)
        return 2
    bad = 0
    for role in roles:
        try:
            r = llm(cfg, role, [{"role": "user", "content": 'Return JSON {"ok": true}.'}], schema=SCHEMA, max_tokens=50)
            print(f"{role:13s} {cfg['models'][role]:28s} OK  json={r['json']} {r['wall_s']:.1f}s")
        except Exception as e:
            bad += 1
            print(f"{role:13s} {cfg['models'][role]:28s} FAIL {e}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
