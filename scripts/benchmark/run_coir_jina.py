"""Compatibility entry point for the historical CoIR command."""
import os


def main():
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    import launch_jina_v35
    from src.benchmark.suite.coir import main as run_coir

    return run_coir(launch_jina_v35)


if __name__ == "__main__":
    raise SystemExit(main())
