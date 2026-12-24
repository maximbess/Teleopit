from scripts import select_ladder_run as launcher


def test_choose_run_then_numeric_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(launcher, "LOGS", tmp_path / "logs")
    monkeypatch.setattr(launcher, "G6", tmp_path / "g6")
    run = launcher.LOGS / "test"
    run.mkdir(parents=True)
    (run / "g6.json").touch()
    (launcher.LOGS / "model_111.pt").touch()
    for model in ("model_2000.pt", "model_10000.pt"):
        (run / model).touch()
    choices = iter(["1", "1"])
    monkeypatch.setattr("builtins.input", lambda _: next(choices))
    cmd = launcher.command([])
    assert cmd[0] == "scripts/g6_view_train.py"
    assert str(run / "model_10000.pt") in cmd
    assert launcher.command(["--record", *cmd[1:]])[0].endswith("record_ladder_video.py")
    launcher.G6.mkdir()
    model = launcher.G6 / "test.pt"
    model.touch()
    monkeypatch.setattr("builtins.input", lambda _: "2")
    assert launcher.command([]) == ["scripts/g6_view_train.py", "--checkpoint", str(model)]
    assert launcher.command(["--checkpoint", str(model)]) == launcher.command([])
    monkeypatch.setattr("builtins.input", lambda _: "3")
    assert launcher.command([]) == ["scripts/g6_view_train.py", "--manual"]
