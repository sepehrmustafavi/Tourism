import marimo

app = marimo.App()


@app.cell
def _():
    import marimo as mo

    mo.md("""# Tourism evaluation
See `docs/EXECUTION.md` for setup, model selection, and resumable execution.""")
    return


if __name__ == "__main__":
    app.run()
