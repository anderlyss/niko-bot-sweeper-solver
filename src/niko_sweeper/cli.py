"""Typer command-line entry point."""

from __future__ import annotations

import typer

from niko_sweeper import __version__

app = typer.Typer(no_args_is_help=True, help="Niko Sweeper Solver command-line tools.")


@app.command()
def version() -> None:
    """Print the application version."""
    typer.echo(__version__)
