from constellid.doctor import collect_diagnostics


def test_doctor_reports_core_runtime() -> None:
    diagnostics = collect_diagnostics()

    assert diagnostics["dependencies"]["torch"] is True
    assert diagnostics["paths"]["train_config"] is True
    assert diagnostics["python"]
