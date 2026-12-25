"""What importing the package costs."""


def test_importing_the_package_does_not_import_pandas():
    """pandas is most of the import time, and only DataFrame views and the
    metrics need it, so `reef-eval --version` or a run should not load it."""
    import subprocess
    import sys

    code = (
        "import sys, reef_eval, reef_eval.cli\n"
        "from reef_eval import Lab, Stream, tasks\n"
        "assert 'pandas' not in sys.modules, 'pandas loaded at import'\n"
        "assert callable(reef_eval.metrics.auc)\n"
        "assert 'pandas' in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)
