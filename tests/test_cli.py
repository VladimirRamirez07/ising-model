from ising.cli import build_parser, main, run


def test_parser_defaults_and_overrides() -> None:
    parser = build_parser()
    defaults = parser.parse_args([])
    assert defaults.size == 16
    assert defaults.snapshots is False

    custom = parser.parse_args(["--size", "8", "--steps", "5", "--snapshots"])
    assert custom.size == 8
    assert custom.steps == 5
    assert custom.snapshots is True


def test_run_writes_observables(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--size",
            "4",
            "--steps",
            "3",
            "--equilibration",
            "5",
            "--measurement",
            "5",
            "--seed",
            "0",
            "--output",
            str(tmp_path),
        ]
    )
    run(args)
    assert (tmp_path / "observables.png").exists()


def test_main_with_snapshots(tmp_path) -> None:
    main(
        [
            "--size",
            "4",
            "--steps",
            "3",
            "--equilibration",
            "5",
            "--measurement",
            "5",
            "--seed",
            "1",
            "--output",
            str(tmp_path),
            "--snapshots",
        ]
    )
    assert (tmp_path / "observables.png").exists()
    assert (tmp_path / "lattice-snapshots.png").exists()
